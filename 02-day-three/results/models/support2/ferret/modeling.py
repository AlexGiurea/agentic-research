"""The model: average of a logistic regression and a gradient-boosted tree model."""
import numpy as np
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression

LOG = ["bili", "crea", "bun", "wblc", "hday", "glucose", "urine", "pafi"]
# distance from a typical healthy value: both too high and too low are bad
DIST = {"meanbp": 90, "hrt": 80, "temp": 37, "sod": 138, "ph": 7.4, "resp": 18, "wblc": 9}


def linear_table(X):
    Z = X.copy()
    for c in LOG:
        Z["log_" + c] = np.log1p(Z[c].clip(lower=0))
    for c, mid in DIST.items():
        Z["dist_" + c] = (Z[c] - mid).abs()
    return Z


def fit(X, y):
    # Cells that are (almost) never empty in the data get the usual value if left empty.
    # Elsewhere "empty" is itself informative and is kept.
    fill = X.median()[X.isna().mean() < 0.01].to_dict()
    X = X.fillna(fill)
    Z = linear_table(X)
    med = Z.median()
    flags = [c for c in Z.columns if Z[c].isna().mean() >= 0.01]
    A = np.hstack([Z.fillna(med).values, Z[flags].isna().values.astype(float)])
    mean, sd = A.mean(0), A.std(0)
    sd[sd == 0] = 1
    lr = LogisticRegression(C=0.1, max_iter=10000).fit((A - mean) / sd, y)
    trees = lgb.train(dict(objective="binary", num_leaves=15, learning_rate=0.01,
                           min_data_in_leaf=40, bagging_fraction=0.8, bagging_freq=1,
                           feature_fraction=0.7, lambda_l2=2, num_threads=1, seed=0,
                           verbose=-1, deterministic=True),
                      lgb.Dataset(X.values, label=y), num_boost_round=500)
    linear = dict(fill=fill, columns=list(Z.columns), median=med.tolist(), flags=flags,
                  mean=mean.tolist(), sd=sd.tolist(), coef=lr.coef_[0].tolist(),
                  intercept=float(lr.intercept_[0]))
    return linear, trees


def predict(X, linear, trees):
    X = X.fillna(linear["fill"])
    Z = linear_table(X)[linear["columns"]]
    A = np.hstack([Z.fillna(dict(zip(linear["columns"], linear["median"]))).values,
                   Z[linear["flags"]].isna().values.astype(float)])
    A = (A - np.array(linear["mean"])) / np.array(linear["sd"])
    p1 = 1 / (1 + np.exp(-(A @ np.array(linear["coef"]) + linear["intercept"])))
    p2 = trees.predict(X.values, num_threads=1)
    return (p1 + p2) / 2
