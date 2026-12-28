"""Tests the model (patients held out in turn), then fits it on everyone and saves model.json and page.html.
Run: python3 train.py"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json, time
import numpy as np, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from common import *

T0 = time.time()
df = read("patients.csv")
t = table(df)
y = (df.readmitted == "<30").astype(int).to_numpy()
g = df.patient_nbr.to_numpy()
alive = ~t.discharge_disposition_id.isin(DIED).to_numpy()


def blanked(part, share, seed):
    """A copy with cells emptied at random; share=None gives every row its own share."""
    rng = np.random.default_rng(seed)
    part = part.copy()
    s = rng.random((len(part), 1)) if share is None else share
    hide = rng.random(part.shape) < s
    for j, c in enumerate(part.columns):
        part.loc[hide[:, j], c] = "" if c in CATEGORICAL else np.nan
    return part


def fit(rows):
    enc = fit_encoding(t.iloc[rows])
    A = encode(t.iloc[rows], enc)
    enc["scale"] = np.maximum(A[:, :N_NUM].std(0), 1e-9).tolist()
    # Add a lighter-weighted copy with empty cells, so the model knows what "not filled in" means.
    A = np.vstack([A, encode(blanked(t.iloc[rows], None, 3), enc)])
    target = np.concatenate([y[rows], y[rows]])
    w = np.concatenate([np.ones(len(rows)), np.full(len(rows), 0.3)])
    lr = LogisticRegression(C=0.03, max_iter=300).fit(linear_matrix(A, enc), target, sample_weight=w)
    params = dict(objective="binary", learning_rate=0.02, num_leaves=15, min_data_in_leaf=200, feature_fraction=0.6,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, cat_smooth=30, cat_l2=20,
                  num_threads=1, verbose=-1, seed=1, deterministic=True)
    trees = lgb.train(params, lgb.Dataset(A, target, weight=w, categorical_feature=list(range(N_NUM, A.shape[1]))), 350)
    return enc, lr, trees


rows = np.flatnonzero(alive)
oof = {k: np.zeros(len(y)) for k in ("linear", "trees", "combined")}
partial = {f: np.zeros(len(y)) for f in (0.3, 0.6, 0.9)}
for i, (tr, va) in enumerate(GroupKFold(4, shuffle=True, random_state=7).split(rows, groups=g[rows])):
    tr, va = rows[tr], rows[va]
    enc, lr, trees = fit(tr)
    B = encode(t.iloc[va], enc)
    oof["linear"][va] = lr.predict_proba(linear_matrix(B, enc))[:, 1]
    oof["trees"][va] = trees.predict(B)
    oof["combined"][va] = (oof["linear"][va] + oof["trees"][va]) / 2
    for f, v in partial.items():
        C = encode(blanked(t.iloc[va], f, 11 + i), enc)
        raw = trees.predict(C)
        v[va] = (lr.predict_proba(linear_matrix(C, enc))[:, 1] + raw) / 2
    print("fold", i, {k: round(roc_auc_score(y[va], v[va]), 4) for k, v in oof.items()}, int(time.time() - T0), "s", flush=True)

res = {k: {"auc": roc_auc_score(y[rows], v[rows]), "logloss": log_loss(y[rows], v[rows])} for k, v in oof.items()}
p = oof["combined"]  # died patients stay at 0, as in predict.py
res["with_blanks"] = {f: [float(v[rows].mean()), roc_auc_score(y[rows], v[rows])] for f, v in partial.items()}
res["all_rows_auc"] = roc_auc_score(y, p)
res["accuracy50"] = float(((p >= 0.5) == y).mean())
res["always_no_accuracy"] = float(1 - y.mean())
res["brier"] = brier_score_loss(y, p)
res["base_rate"] = float(y.mean())
res["flagged50"] = int((p >= 0.5).sum())
res["right50"] = int(y[p >= 0.5].sum())
order = np.argsort(-p)
res["top"] = {f: [float(y[order[:int(len(y) * f)]].mean()), float(y[order[:int(len(y) * f)]].sum() / y.sum())] for f in (0.05, 0.1, 0.2)}
res["calibration"] = [[float(p[i].mean()), float(y[i].mean())] for i in np.array_split(np.argsort(p), 10)]
print(json.dumps(res, indent=1), flush=True)
json.dump(res, open("results.json", "w"))

enc, lr, trees = fit(rows)


def tree(n):
    if "leaf_value" in n:
        return n["leaf_value"]
    cat = n["decision_type"] == "=="
    th = [int(v) for v in str(n["threshold"]).split("||")] if cat else n["threshold"]
    return [n["split_feature"], th, tree(n["left_child"]), tree(n["right_child"])]


model = {"enc": enc, "intercept": float(lr.intercept_[0]), "coef": lr.coef_[0].tolist(),
         "trees": [tree(x["tree_structure"]) for x in trees.dump_model()["tree_info"]],
         "average_rate": float(y.mean())}
json.dump(model, open("model.json", "w"), separators=(",", ":"))
print("saved", int(time.time() - T0), "s")
page = open("page_template.html").read().replace("__MODEL__", open("model.json").read())
open("page.html", "w").write(page)
