import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit, GroupKFold

import predict as P

df = pd.read_csv(os.path.join(HERE, "patients.csv"), dtype=str, keep_default_na=False)
y = (df["readmitted"] == "<30").astype(int).to_numpy()
groups = df["patient_nbr"].to_numpy()

# category dictionaries from the full file (values only, no outcomes)
categories = {}
for c in P.CATEGORICAL_COLS:
    vals = sorted({v for v in (P.canon_value(c, x) for x in df[c]) if v is not None})
    categories[c] = {v: i for i, v in enumerate(vals)}
meta = {"feature_names": P.NUMERIC_COLS + P.CATEGORICAL_COLS,
        "categories": categories}
cat_idx = list(range(len(P.NUMERIC_COLS), len(meta["feature_names"])))
X = P.featurize(df, meta)

params = dict(objective="binary", learning_rate=0.03, num_leaves=31,
              min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, num_threads=1, verbose=-1, seed=0,
              cat_smooth=20, min_data_per_group=100)

def fit(Xtr, ytr, rounds=None, Xva=None, yva=None):
    dtr = lgb.Dataset(Xtr, ytr, categorical_feature=cat_idx, free_raw_data=False)
    if rounds is None:
        dva = lgb.Dataset(Xva, yva, reference=dtr, categorical_feature=cat_idx)
        b = lgb.train(params, dtr, 3000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(150, verbose=False)])
        return b, b.best_iteration
    return lgb.train(params, dtr, rounds), rounds

def report(name, yt, p):
    pred = (p >= 0.5).astype(int)
    top = np.argsort(-p)
    k10 = int(0.10 * len(p)); k20 = int(0.20 * len(p))
    rec10 = yt[top[:k10]].sum() / max(yt.sum(), 1)
    rec20 = yt[top[:k20]].sum() / max(yt.sum(), 1)
    return dict(name=name, auc=roc_auc_score(yt, p), brier=brier_score_loss(yt, p),
                accuracy50=accuracy_score(yt, pred),
                precision50=precision_score(yt, pred, zero_division=0),
                recall50=recall_score(yt, pred, zero_division=0),
                base_rate=yt.mean(), mean_pred=p.mean(),
                recall_top10=rec10, recall_top20=rec20,
                always_no_accuracy=1 - yt.mean())

# 1) hold-out test split by patient
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
tr_idx, te_idx = next(gss.split(X, y, groups))
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=1)
a, b_ = next(gss2.split(X[tr_idx], y[tr_idx], groups[tr_idx]))
sub_tr, sub_va = tr_idx[a], tr_idx[b_]
bst, best_it = fit(X[sub_tr], y[sub_tr], None, X[sub_va], y[sub_va])
print("best iterations", best_it, flush=True)
bst_fixed, _ = fit(X[tr_idx], y[tr_idx], max(int(best_it * 1.1), 50))
p_test = bst_fixed.predict(X[te_idx], num_threads=1)
res_test = report("holdout_test", y[te_idx], p_test)
print(res_test, flush=True)

# 2) 5-fold grouped CV for an honest spread
gkf = GroupKFold(n_splits=5)
rows = []
for k, (tr, te) in enumerate(gkf.split(X, y, groups)):
    m, _ = fit(X[tr], y[tr], max(int(best_it * 1.1), 50))
    p = m.predict(X[te], num_threads=1)
    r = report(f"fold{k}", y[te], p)
    rows.append(r); print(r, flush=True)
cv = pd.DataFrame(rows)
summary = {c: [float(cv[c].mean()), float(cv[c].std())] for c in
           ["auc", "brier", "accuracy50", "precision50", "recall50", "recall_top10", "recall_top20", "always_no_accuracy"]}
print(summary, flush=True)

# 3) final model on all rows
final, _ = fit(X, y, max(int(best_it * 1.1), 50))
final.save_model(os.path.join(HERE, "model.txt"))
with open(os.path.join(HERE, "model_meta.json"), "w") as f:
    json.dump(meta, f)
with open(os.path.join(HERE, "cv_summary.json"), "w") as f:
    json.dump({"holdout_test": res_test, "cv_mean_std": summary,
               "best_iter": best_it, "final_rounds": int(best_it * 1.1)}, f, indent=2, default=float)
print("saved", flush=True)
