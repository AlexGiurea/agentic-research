"""Fit the three models on patients.csv and save them to model.joblib."""
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
import joblib, numpy as np, pandas as pd
import lightgbm as lgb, xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from features import build, CATEGORIES, EVENTS

WEIGHTS = [0.5, 0.25, 0.25]


def make_models(columns):
    cats = [c for c in columns if c in CATEGORIES or c.endswith("_by_d3")]
    nums = [c for c in columns if c not in cats]
    prep = ColumnTransformer([
        ("n", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), nums),
        ("c", make_pipeline(SimpleImputer(strategy="constant", fill_value=-1),
                            OneHotEncoder(handle_unknown="ignore")), cats)])
    return [
        make_pipeline(prep, LogisticRegression(C=0.1, max_iter=5000)),
        lgb.LGBMClassifier(n_estimators=400, learning_rate=0.015, num_leaves=15, min_child_samples=60,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5,
                           n_jobs=1, verbose=-1),
        xgb.XGBClassifier(n_estimators=500, learning_rate=0.015, max_depth=3, min_child_weight=10,
                          subsample=0.8, colsample_bytree=0.7, reg_lambda=5, n_jobs=1)]


def fit(X, y):
    return [m.fit(X, y) for m in make_models(list(X.columns))]


def predict(models, X):
    return sum(w * m.predict_proba(X)[:, 1] for w, m in zip(WEIGHTS, models))


def load():
    d = pd.read_csv("patients.csv")
    days = (pd.to_datetime(d.death_date) - pd.to_datetime(d.arrival_date)).dt.days
    followed = (pd.to_datetime(d.last_news_date) - pd.to_datetime(d.arrival_date)).dt.days
    dead = days <= 182
    known = dead | (followed >= 182)  # drop anyone whose six-month status is unknown
    return d[known], build(d[known]), (~dead[known]).astype(int).values


if __name__ == "__main__":
    _, X, y = load()
    joblib.dump(fit(X, y), "model.joblib", compress=3)
    print("saved model.joblib, patients used:", len(y))
