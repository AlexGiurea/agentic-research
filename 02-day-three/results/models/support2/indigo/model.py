"""The prediction recipe: three models averaged, trained on the patients plus copies with cells blanked at random
(so that an incomplete row for a new patient still gets a sensible answer)."""
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from features import build

BLANK = [0.1, 0.25, 0.45]      # share of cells blanked in each extra copy
OUTCOME = ["death", "d.time"]


def make_models(seed=0):
    return [
        xgb.XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=3, min_child_weight=5, subsample=0.7,
                          colsample_bytree=0.3, reg_lambda=5, n_jobs=1, random_state=seed),
        lgb.LGBMClassifier(n_estimators=400, learning_rate=0.025, num_leaves=8, min_child_samples=40, subsample=0.7,
                           subsample_freq=1, colsample_bytree=0.3, reg_lambda=10, verbose=-1, n_jobs=1, random_state=seed),
        make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                      LogisticRegression(C=0.02, max_iter=3000)),
    ]


def fit(raw, y, seed=0):
    rng = np.random.default_rng(seed)
    raw = raw.drop(columns=OUTCOME, errors="ignore")
    parts, w = [build(raw)], [np.full(len(raw), 0.7)]
    for f in BLANK:
        parts.append(build(raw.mask(rng.random(raw.shape) < f)))
        w.append(np.full(len(raw), 0.3 / len(BLANK)))
    X, yy, w = pd.concat(parts, ignore_index=True), np.tile(y, len(parts)), np.concatenate(w)
    models = make_models(seed)
    for m in models:
        if hasattr(m, "steps"):
            m.fit(X, yy, logisticregression__sample_weight=w)
        else:
            m.fit(X, yy, sample_weight=w)
    return models


def predict(models, raw, parts=False):
    X = build(raw)
    p = np.clip([m.predict_proba(X)[:, 1] for m in models], 1e-4, 1 - 1e-4)
    z = np.log(p / (1 - p)).mean(axis=0)
    out = 1 / (1 + np.exp(-z))
    return (out, p) if parts else out
