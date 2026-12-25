"""Rebuilds model.json from patients.csv and prints how accurate the method is."""
import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from features import NAMES, make_features
from model import predict_one_model

here = os.path.dirname(os.path.abspath(__file__))


def compact(node):
    if "leaf_value" in node:
        return node["leaf_value"]
    return [node["split_feature"], node["threshold"], bool(node["default_left"]),
            node["missing_type"] == "NaN", compact(node["left_child"]), compact(node["right_child"])]


def blanked_copy(X, seed=1):
    """A copy of the patients with random boxes emptied, so the model copes with half-filled forms."""
    rng = np.random.default_rng(seed)
    B = X.copy()
    fields = sorted({n.split("=")[0] for n in NAMES})
    rate = rng.uniform(0, 1, len(B))
    for f in fields:
        cols = [i for i, n in enumerate(NAMES) if n.split("=")[0] == f]
        rows = np.where(rng.uniform(0, 1, len(B)) < rate)[0]
        B[np.ix_(rows, cols)] = np.nan
    return B


def fit(X, y):
    X = X.to_numpy()
    X = np.vstack([X, blanked_copy(X)])
    y = np.concatenate([y, y])
    median = np.nanmedian(X, axis=0)
    miss = np.isnan(X)
    filled = np.where(miss, median, X)
    scale = filled.std(axis=0)
    scale[scale == 0] = 1
    used = np.where(miss.any(axis=0))[0]
    mscale = miss[:, used].std(axis=0)
    A = np.hstack([(filled - median) / scale, miss[:, used] / mscale])
    lr = LogisticRegression(C=0.05, max_iter=5000).fit(A, y)
    coef = lr.coef_[0]
    missing_weight = np.zeros(X.shape[1])
    missing_weight[used] = coef[X.shape[1]:] / mscale
    trees = lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.012, num_leaves=15, min_child_samples=80,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=2,
        n_jobs=1, verbose=-1, random_state=0).fit(X, y)
    m = {"names": NAMES,
         "logistic": {"median": median.tolist(), "weight": (coef[:X.shape[1]] / scale).tolist(),
                      "missing_weight": missing_weight.tolist(), "intercept": float(lr.intercept_[0])},
         "trees": [compact(t["tree_structure"]) for t in trees.booster_.dump_model()["tree_info"]]}
    return m, trees


def scores(y, p):
    return {"auc": round(roc_auc_score(y, p), 4), "accuracy": round(accuracy_score(y, p > 0.5), 4),
            "brier": round(brier_score_loss(y, p), 4)}


if __name__ == "__main__":
    d = pd.read_csv(os.path.join(here, "patients.csv"))
    X = make_features(d)
    y = (d["d.time"] > 182).astype(int).to_numpy()

    # 1. Honest test: hide 1 patient in 5, train on the rest, score the hidden ones.
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=7, stratify=y)
    m, trees = fit(X.iloc[tr], y[tr])
    T = X.iloc[te].to_numpy()
    p = predict_one_model(m, T)
    print("held-out patients:", len(te), scores(y[te], p), "alive share:", round(y[te].mean(), 3))
    # check that the saved-file arithmetic matches the tree library
    direct = trees.predict_proba(T)[:, 1]
    lr_only = predict_one_model({**m, "trees": []}, T) * 2 - 0.5
    print("max export mismatch:", np.abs((lr_only + direct) / 2 - p).max())
    rng = np.random.default_rng(0)
    boot = [roc_auc_score(y[te][i], p[i]) for i in (rng.integers(0, len(te), len(te)) for _ in range(1000))]
    print("auc 95% range:", np.percentile(boot, [2.5, 97.5]).round(3))
    for lo in np.arange(0, 1, 0.2):
        s = (p >= lo) & (p < lo + 0.2)
        print(f"said {lo:.0%}-{lo+.2:.0%}: n={s.sum()} mean said={p[s].mean():.2f} actually alive={y[te][s].mean():.2f}")
    basic = ["age", "num.co", "aps", "scoma", "meanbp", "hrt", "resp", "temp"]
    keep = np.array([n in basic or n.startswith(("sex=", "dzgroup=", "ca=")) for n in NAMES])
    print("only basic fields typed:", scores(y[te], predict_one_model(m, np.where(keep, T, np.nan))))
    bare = np.array([n == "age" or n.startswith("dzgroup=") for n in NAMES])
    print("only age and illness:", scores(y[te], predict_one_model(m, np.where(bare, T, np.nan))))
    groups = {}
    for i, n in enumerate(NAMES):
        groups.setdefault(n.split("=")[0], []).append(i)
    base = roc_auc_score(y[te], p)
    drops = {}
    for g, cols in groups.items():
        S = T.copy()
        S[:, cols] = S[rng.permutation(len(S))][:, cols]
        drops[g] = base - roc_auc_score(y[te], predict_one_model(m, S))
    print("what matters:", [(g, round(v, 4)) for g, v in sorted(drops.items(), key=lambda kv: -kv[1])[:10]])

    # 2. Final model uses every patient.
    final, _ = fit(X, y)
    with open(os.path.join(here, "model.json"), "w") as f:
        json.dump(final, f, separators=(",", ":"))
