"""Builds model.json from patients.csv and reports how accurate the method is.
Usage: python3 train.py"""
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from features import CATS, NAMES, NUM, matrix, target
from model import EDGES, predict

GROUPS = [[i] for i in range(len(NUM))]
_k = len(NUM)
for _v in CATS.values():
    GROUPS.append(list(range(_k, _k + len(_v))))
    _k += len(_v)


def blank(X, frac, rng):
    """Empty out whole spreadsheet cells at random. frac: one share, or one per row."""
    X = X.copy()
    f = frac if np.ndim(frac) == 0 else frac[:, None]
    mask = rng.random((len(X), len(GROUPS))) < f
    for j, g in enumerate(GROUPS):
        X[np.ix_(mask[:, j], g)] = np.nan
    return X


def lgb_export(booster):
    out = []
    for info in booster.dump_model()["tree_info"]:
        nodes = []

        def walk(n):
            at = len(nodes)
            nodes.append(None)
            if "leaf_value" in n:
                nodes[at] = n["leaf_value"]
            else:
                if n["missing_type"] == "NaN":
                    side = 0 if n["default_left"] else 1
                else:
                    assert n["missing_type"] == "None"
                    side = 2
                nodes[at] = [n["split_feature"], n["threshold"], walk(n["left_child"]), walk(n["right_child"]), side]
            return at

        walk(info["tree_structure"])
        out.append(nodes)
    return out


def xgb_export(booster):
    out = []
    for text in booster.get_dump(dump_format="json"):
        nodes = []

        def walk(n):
            at = len(nodes)
            nodes.append(None)
            if "leaf" in n:
                nodes[at] = n["leaf"]
            else:
                kids = {c["nodeid"]: c for c in n["children"]}
                # xgboost goes left when value < split (single precision)
                limit = float(np.nextafter(np.float32(n["split_condition"]), np.float32(-np.inf)))
                left = walk(kids[n["yes"]])
                right = walk(kids[n["no"]])
                nodes[at] = [int(n["split"][1:]), limit, left, right, 0 if n["missing"] == n["yes"] else 1]
            return at

        walk(json.loads(text))
        out.append(nodes)
    return out


def fit(X, y, days, died, check=False):
    rng = np.random.default_rng(1)
    # each patient twice: as recorded, and with some cells emptied, so blanks are handled well
    X2 = np.vstack([X, blank(X, rng.random(len(X)) * 0.6, rng)])
    y2, days2, died2 = np.r_[y, y], np.r_[days, days], np.r_[died, died]

    med = np.nan_to_num(np.nanmedian(X2, axis=0))
    flags = [j for j in range(X2.shape[1]) if np.isnan(X2[:, j]).any()]
    Z = np.column_stack([np.where(np.isnan(X2), med, X2), np.isnan(X2[:, flags])])
    mean, scale = Z.mean(0), Z.std(0)
    scale[scale == 0] = 1
    Zs = np.clip((Z - mean) / scale, -8, 8)
    lr = LogisticRegression(C=0.05, max_iter=5000).fit(Zs, y2)

    a = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.01, num_leaves=15, min_child_samples=60,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=2,
                           n_jobs=1, verbose=-1).fit(X2, y2)
    b = xgb.XGBClassifier(n_estimators=600, learning_rate=0.01, max_depth=4, min_child_weight=10,
                          subsample=0.8, colsample_bytree=0.6, reg_lambda=2, base_score=0.5,
                          n_jobs=1).fit(X2, y2)
    # third tree model: chance of dying in each time step, among those still alive at its start
    R, L = [], []
    for k in range(len(EDGES) - 1):
        at = days2 > EDGES[k]
        R.append(np.column_stack([X2[at], np.full(at.sum(), k)]))
        L.append(((died2[at] == 1) & (days2[at] <= EDGES[k + 1])).astype(int))
    h = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.01, num_leaves=15, min_child_samples=160,
                           colsample_bytree=0.6, reg_lambda=5, n_jobs=1, verbose=-1).fit(np.vstack(R), np.concatenate(L))

    model = {
        "logit": {"median": med.tolist(), "flags": flags, "mean": mean.tolist(), "scale": scale.tolist(),
                  "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])},
        "lgb": lgb_export(a.booster_),
        "xgb": xgb_export(b.get_booster()),
        "xgb_base": 0.0,  # logit of base_score 0.5
        "hazard": lgb_export(h.booster_),
    }
    if check:  # the exported numbers must reproduce the libraries' own answers
        from model import parts
        T = blank(X[:200], 0.3, np.random.default_rng(3))
        got = parts(model, T)
        for name, want in (("lgb", a.predict_proba(T)[:, 1]), ("xgb", b.predict_proba(T)[:, 1])):
            gap = np.abs(got[name] - want).max()
            assert gap < 1e-5, (name, gap)
        alive = np.ones(len(T))
        for k in range(len(EDGES) - 1):
            alive *= 1 - h.predict_proba(np.column_stack([T, np.full(len(T), k)]))[:, 1]
        assert np.abs(got["hazard"] - alive).max() < 1e-9
        print("exported model matches the libraries")
    return model


def scores(y, p):
    return {"auc": round(float(roc_auc_score(y, p)), 4), "accuracy": round(float(accuracy_score(y, p >= 0.5)), 4),
            "brier": round(float(brier_score_loss(y, p)), 4), "log_loss": round(float(log_loss(y, p)), 4)}


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    d = pd.read_csv(os.path.join(here, "patients.csv"))
    X, y = matrix(d), target(d)
    days, died = d["d.time"].to_numpy(), d["death"].to_numpy()
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=7)
    res = {}

    oof = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(tr, y[tr]):
        A, B = tr[a], tr[b]
        oof[B] = predict(fit(X[A], y[A], days[A], died[A]), X[B])
    res["cross_validation"] = scores(y[tr], oof[tr])
    print("cross-validation", res["cross_validation"], flush=True)

    m = fit(X[tr], y[tr], days[tr], died[tr], check=True)
    p = predict(m, X[te])
    res["holdout"] = scores(y[te], p)
    res["holdout_n"] = len(te)
    rng = np.random.default_rng(11)
    boot = []
    for _ in range(2000):
        i = rng.integers(0, len(te), len(te))
        boot.append((roc_auc_score(y[te][i], p[i]), accuracy_score(y[te][i], p[i] >= 0.5)))
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    res["holdout_95"] = {"auc": [round(lo[0], 3), round(hi[0], 3)], "accuracy": [round(lo[1], 3), round(hi[1], 3)]}
    res["base_rate_alive"] = round(float(y.mean()), 4)
    q = pd.qcut(p, 5, labels=False)
    res["calibration"] = [[round(float(p[q == g].mean()), 3), round(float(y[te][q == g].mean()), 3), int((q == g).sum())]
                          for g in range(5)]
    res["holdout_with_blanks"] = {str(f): scores(y[te], predict(m, blank(X[te], f, np.random.default_rng(5))))
                                  for f in (0.2, 0.5)}
    res["groups"] = {g: scores(y[te][(d.dzclass.to_numpy()[te] == g)], p[d.dzclass.to_numpy()[te] == g])
                     for g in CATS["dzclass"]}
    # how much accuracy is lost when one item is scrambled between patients
    items = {n: g for n, g in zip(NUM + list(CATS), GROUPS)}
    items["illness (dzgroup + dzclass)"] = items.pop("dzgroup") + items.pop("dzclass")
    items["daily-activity scores (adlp, adls, adlsc)"] = items.pop("adlp") + items.pop("adls") + items.pop("adlsc")
    imp = {}
    for name, g in items.items():
        drop = []
        for s in range(3):
            T = X[te].copy()
            T[:, g] = T[np.random.default_rng(s).permutation(len(T))][:, g]
            drop.append(res["holdout"]["auc"] - roc_auc_score(y[te], predict(m, T)))
        imp[name] = round(float(np.mean(drop)), 4)
    res["importance"] = dict(sorted(imp.items(), key=lambda kv: -kv[1]))
    print(json.dumps(res, indent=1))
    with open(os.path.join(here, "results.json"), "w") as f:
        json.dump(res, f, indent=1)

    with open(os.path.join(here, "model.json"), "w") as f:
        json.dump(fit(X, y, days, died, check=True), f, separators=(",", ":"))


if __name__ == "__main__":
    main()
