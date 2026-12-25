"""Rebuilds model.json from patients.csv and tests it. Run: python3 train.py"""
import json
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from features import build
from score import DEVS, linear_inputs, predict

warnings.filterwarnings("ignore")

def add_blanked_copies(X, y, seed=0):
    """Adds a copy of the data with inputs randomly erased, so blank cells are handled sensibly."""
    rng = np.random.default_rng(seed)
    B = X.copy()
    groups = {}
    for c in X:
        groups.setdefault(c.split("=")[0], []).append(c)
    p = rng.uniform(0, 1, len(X))
    for g, cols in groups.items():
        erase = rng.uniform(size=len(X)) < p * (0.3 if g in ("age", "dzgroup", "ca", "sex") else 1)
        B.loc[erase, cols] = np.nan
    return pd.concat([X, B], ignore_index=True), np.concatenate([y, y])

def fit(X, y):
    X, y = add_blanked_copies(X, y)
    center = {c: float(X[c].median()) for c in DEVS}
    Z = pd.DataFrame([linear_inputs(r, center) for r in X.to_dict("records")])
    for c in [c for c in Z if Z[c].isna().any()]:
        Z["na_" + c] = Z[c].isna().astype(float)
    fill = Z.median().fillna(0)
    Z = Z.fillna(fill)
    mu, sd = Z.mean(), Z.std().replace(0, 1)
    lr = LogisticRegression(C=0.05, max_iter=2000).fit(((Z - mu) / sd).clip(-6, 6), y)
    linear = dict(names=list(Z.columns), coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]),
                  fill=fill.tolist(), mean=mu.tolist(), sd=sd.tolist(), dev_center=center)
    names = list(X.columns)
    booster = lgb.train(dict(objective="binary", learning_rate=0.01, num_leaves=15, min_data_in_leaf=40,
                             bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.6, lambda_l2=3,
                             num_threads=1, verbose=-1, seed=0, deterministic=True),
                        lgb.Dataset(X.values, y), num_boost_round=600)

    def slim(n):
        if "leaf_value" in n:
            return {"v": n["leaf_value"]}
        return {"f": n["split_feature"], "t": n["threshold"], "d": int(n["default_left"]),
                "m": n["missing_type"], "l": slim(n["left_child"]), "r": slim(n["right_child"])}

    trees = [slim(t["tree_structure"]) for t in booster.dump_model()["tree_info"]]
    return dict(linear=linear, trees=dict(names=names, trees=trees)), booster

def main():
    d = pd.read_csv("patients.csv")
    X = build(d)
    y = (d["d.time"] > 182).astype(int).values
    basics = ["age", "num.co"] + [c for c in X if c.split("=")[0] in ("sex", "dzgroup", "ca")]
    reps = 1
    oof, few, noaps = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    per_rep = []
    for rep in range(reps):
        this = np.zeros(len(y))
        for tr, te in StratifiedKFold(10, shuffle=True, random_state=100 + rep).split(X, y):
            model, _ = fit(X.iloc[tr], y[tr])
            this[te] = predict(X.iloc[te], model)
            if rep == 0:
                b = X.iloc[te].copy()
                b[[c for c in b if c not in basics]] = np.nan
                few[te] = predict(b, model)
                a = X.iloc[te].copy()
                a["aps"] = np.nan
                noaps[te] = predict(a, model)
        oof += this / reps
        per_rep.append((roc_auc_score(y, this), accuracy_score(y, this > .5)))
        print("repeat", rep, per_rep[-1], flush=True)

    res = dict(n=len(y), alive_rate=float(y.mean()),
               auc=float(np.mean([r[0] for r in per_rep])),
               accuracy=float(np.mean([r[1] for r in per_rep])),
               brier=brier_score_loss(y, oof),
               auc_basics_only=roc_auc_score(y, few), acc_basics_only=accuracy_score(y, few > .5),
               auc_no_aps=roc_auc_score(y, noaps))
    print(json.dumps(res, indent=1))
    bands = pd.cut(oof, [0, .2, .4, .6, .8, 1])
    print(pd.DataFrame({"pred": oof, "true": y}).groupby(bands).agg(["mean", "size"]))
    for g in sorted(d.dzgroup.unique()):
        m = (d.dzgroup == g).values
        print(g, m.sum(), round(y[m].mean(), 3), round(roc_auc_score(y[m], oof[m]), 3),
              round(accuracy_score(y[m], oof[m] > .5), 3))
    sure = (oof > .8) | (oof < .2)
    print("confident share", sure.mean(), accuracy_score(y[sure], oof[sure] > .5))

    model, booster = fit(X, y)
    model["results"] = res
    with open("model.json", "w") as fh:
        json.dump(model, fh, separators=(",", ":"))
    from score import tree_part
    mine = np.array([tree_part(r, model["trees"]) for r in X.to_dict("records")])
    print("tree export max difference", np.abs(mine - booster.predict(X.values)).max())
    # Which inputs matter: drop in AUC when a whole input is shuffled (on training data).
    rng = np.random.default_rng(0)
    S = X.sample(1500, random_state=0)
    ys = y[X.index.get_indexer(S.index)]
    base = roc_auc_score(ys, predict(S, model))
    groups = {}
    for c in X:
        groups.setdefault(c.split("=")[0], []).append(c)
    imp = {}
    for g, cols in groups.items():
        P = S.copy()
        P[cols] = S[cols].values[rng.permutation(len(S))]
        imp[g] = base - roc_auc_score(ys, predict(P, model))
    print(pd.Series(imp).sort_values(ascending=False).head(10))

if __name__ == "__main__":
    main()
