"""Rebuilds model.json from patients.csv:  python3 train.py  (also prints the held-back test results)."""
import json
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from common import DEV, LOG, features, lr_matrix, predict

warnings.filterwarnings("ignore")
HORIZONS = [14, 30, 60, 90, 135, 182, 250, 343]  # everyone still alive was followed at least 344 days


def compact(node):
    if "leaf_value" in node:
        return node["leaf_value"]
    miss = None if node["missing_type"] == "None" else node["default_left"]
    return [node["split_feature"], node["threshold"], miss,
            compact(node["left_child"]), compact(node["right_child"])]


def dump(m):
    return [compact(t["tree_structure"]) for t in m.booster_.dump_model()["tree_info"]]


def fit(d):
    raw = features(d)
    numeric = [c for c in raw.columns if "=" not in c]
    fill = {c: float(raw[c].median()) for c in numeric if raw[c].isna().mean() < 0.05}
    X = raw.fillna(value=fill)
    t, dead = d["d.time"].to_numpy(), d["death"].to_numpy()
    y = (~((dead == 1) & (t <= 182))).astype(int)

    Z = X.copy()
    for c in LOG:
        Z["log_" + c] = np.log1p(Z[c].clip(lower=0))
    for c, n in DEV.items():
        Z["dev_" + c] = (Z[c] - n).abs()
    indicators = [c for c in Z.columns if Z[c].isna().any()]
    med = Z.median()
    A = np.hstack([Z.fillna(med).to_numpy(), Z[indicators].isna().to_numpy(float)])
    scale = A.std(0)
    scale[scale == 0] = 1
    lr = {"columns": list(Z.columns), "indicators": indicators, "median": med.tolist(),
          "mean": A.mean(0).tolist(), "scale": scale.tolist()}
    m = LogisticRegression(C=0.1, max_iter=5000).fit((A - A.mean(0)) / scale, y)
    lr["coef"], lr["intercept"] = m.coef_[0].tolist(), float(m.intercept_[0])

    common = dict(subsample=0.8, subsample_freq=1, colsample_bytree=0.6, n_jobs=1, verbose=-1,
                  num_leaves=15, n_estimators=600)
    a = lgb.LGBMClassifier(learning_rate=0.01, min_child_samples=40, reg_lambda=2, **common)
    a.fit(X.to_numpy(), y)
    stacked = np.vstack([np.column_stack([X.to_numpy(), np.full(len(X), h)]) for h in HORIZONS])
    target = np.concatenate([(~((dead == 1) & (t <= h))).astype(int) for h in HORIZONS])
    b = lgb.LGBMClassifier(learning_rate=0.015, min_child_samples=300, reg_lambda=5, **common)
    b.fit(stacked, target)
    model = {"columns": list(X.columns), "fill": fill, "lr": lr,
             "trees_direct": dump(a), "trees_horizon": dump(b)}

    # check that our own tree reader agrees with LightGBM, including empty cells
    P = X.to_numpy()[:300].copy()
    P[np.random.default_rng(0).random(P.shape) < 0.3] = np.nan
    from common import tree_sum
    assert np.allclose(1 / (1 + np.exp(-tree_sum(P, model["trees_direct"]))), a.predict_proba(P)[:, 1])
    return model


def alive(d):
    return (~((d["death"] == 1) & (d["d.time"] <= 182))).astype(int).to_numpy()


if __name__ == "__main__":
    d = pd.read_csv("patients.csv")
    dev, test = train_test_split(np.arange(len(d)), test_size=1000, stratify=alive(d), random_state=2024)
    m = fit(d.iloc[dev])
    T = d.iloc[test].reset_index(drop=True)
    y = alive(T)

    def score(df, label):
        p = predict(df, m)
        print(f"{label:28s} auc {roc_auc_score(y, p):.4f} acc {accuracy_score(y, p > .5):.4f} "
              f"brier {brier_score_loss(y, p):.4f}")
        return p

    p = score(T, "held-back test")
    rng = np.random.default_rng(1)
    boot = [rng.integers(0, 1000, 1000) for _ in range(1000)]
    print("auc 95%", np.percentile([roc_auc_score(y[i], p[i]) for i in boot], [2.5, 97.5]))
    print("acc 95%", np.percentile([accuracy_score(y[i], p[i] > .5) for i in boot], [2.5, 97.5]))
    print("base rate", y.mean())
    for lo in np.arange(0, 1, .2):
        k = (p >= lo) & (p < lo + .2)
        print(f"said {lo:.1f}-{lo+.2:.1f}: n={k.sum()} predicted {p[k].mean():.2f} actual {y[k].mean():.2f}")

    base = roc_auc_score(y, p)
    groups = {"type of illness": ["dzgroup", "dzclass"], "cancer spread": ["ca"], "age": ["age"],
              "coma score": ["scoma"], "severity score (aps)": ["aps"], "do-not-resuscitate": ["dnr", "dnrday"],
              "daily-activity help": ["adlp", "adls", "adlsc"], "day in hospital": ["hday"],
              "other illnesses": ["num.co", "diabetes", "dementia"],
              "blood/urine tests": ["wblc", "alb", "bili", "crea", "sod", "ph", "glucose", "bun", "urine", "pafi"],
              "vital signs": ["meanbp", "hrt", "resp", "temp"],
              "sex, race, income, school": ["sex", "race", "income", "edu"]}
    for name, cols in groups.items():
        drops = []
        for _ in range(3):
            S = T.copy()
            S[cols] = T[cols].iloc[rng.permutation(1000)].to_numpy()
            drops.append(base - roc_auc_score(y, predict(S, m)))
        print(f"importance {name:28s} {np.mean(drops):.4f}")
    basic = T.copy()
    for c in basic.columns.difference(["age", "sex", "dzgroup", "dzclass", "ca", "death", "d.time"]):
        basic[c] = np.nan
    score(basic, "only age/sex/illness/cancer")
    S = T.copy()
    S[["dnr", "dnrday"]] = np.nan
    score(S, "without dnr")

    with open("model.json", "w") as f:
        json.dump(fit(d), f, separators=(",", ":"))
    print("saved model.json")
