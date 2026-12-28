"""The main model (average of three methods) and a backup model for patients with empty cells."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


def make_model():
    parts = [(f"boost{s}", lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.025, num_leaves=6, min_child_samples=40, subsample=0.7,
        subsample_freq=1, colsample_bytree=0.5, reg_lambda=10, n_jobs=1, verbose=-1, random_state=s))
        for s in range(3)]
    parts.append(("curves", make_pipeline(
        SplineTransformer(n_knots=5, degree=3, knots="quantile", extrapolation="linear"),
        StandardScaler(), LogisticRegression(C=0.01, max_iter=3000))))
    parts.append(("forest", ExtraTreesClassifier(
        400, min_samples_leaf=8, max_features=0.4, n_jobs=1, random_state=0)))
    vote = VotingClassifier(parts, voting="soft", weights=[2, 2, 2, 5, 4], n_jobs=1)
    # Empty cells are filled with the middle value seen in the training patients
    return make_pipeline(SimpleImputer(strategy="median").set_output(transform="pandas"), vote)


# Cells that are practically always filled in. If any is empty, the "gaps" model helps out.
USUAL = ["age", "num.co", "scoma", "aps", "hday", "diabetes", "dementia", "meanbp", "hrt", "resp",
         "temp", "sod", "male", "dz_CHF", "ca", "dnr_day3"]


def blank_out(X, share, rng):
    """Empties a random share of the cells (the illness group counts as one cell)."""
    dz = [c for c in X if c.startswith("dz_")]
    cols = [[c] for c in X if c not in dz] + [dz]
    X = X.copy()
    for group in cols:
        X.loc[rng.random(len(X)) < share, group] = np.nan
    return X


def fit_gaps_model(X, y):
    """Learns from copies of the patients with few to nearly all cells emptied."""
    rng = np.random.default_rng(0)
    shares = [0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 0.95]
    big = pd.concat([blank_out(X, s, rng) for s in shares], ignore_index=True)
    return lgb.LGBMClassifier(
        n_estimators=600, learning_rate=0.03, num_leaves=12, min_child_samples=200, subsample=0.7,
        subsample_freq=1, colsample_bytree=0.5, reg_lambda=10, n_jobs=1, verbose=-1,
        random_state=0).fit(big, np.tile(np.asarray(y), len(shares)))


def predict(models, X):
    """Few usual cells empty: average of both models. More than three: the gaps model alone."""
    empty = X[USUAL].isna().sum(axis=1).to_numpy()
    p = np.zeros(len(X))
    for rows, names in ((empty == 0, ["full"]), ((empty > 0) & (empty <= 3), ["full", "gaps"]), (empty > 3, ["gaps"])):
        if rows.any():
            p[rows] = np.mean([models[n].predict_proba(X[rows])[:, 1] for n in names], axis=0)
    return p
