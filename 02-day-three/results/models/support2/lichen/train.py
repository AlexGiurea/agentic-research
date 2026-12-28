"""Tests the method on held-out patients, then trains on everyone and saves model.joblib."""
import json
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import features

d = pd.read_csv("patients.csv")
y = (~((d["death"] == 1) & (d["d.time"] <= 182))).astype(int).values


def members(trees=True):
    m = [
        make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                      LogisticRegression(C=0.1, max_iter=5000)),
        lgb.LGBMClassifier(n_estimators=400, learning_rate=0.015, num_leaves=15, min_child_samples=40,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=2,
                           n_jobs=1, verbose=-1),
        xgb.XGBClassifier(n_estimators=500, learning_rate=0.015, max_depth=3, min_child_weight=8,
                          subsample=0.8, colsample_bytree=0.7, reg_lambda=2, n_jobs=1),
    ]
    if trees:
        m.append(make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                               RandomForestClassifier(300, min_samples_leaf=5, n_jobs=1, random_state=0)))
    return m


def fit(X, t, trees=True):
    # Columns that were never empty in training get a typical value if a new patient lacks them.
    fill = X.median()[X.columns[X.notna().all()]].to_dict()
    return {"fill": fill, "columns": list(X.columns), "models": [m.fit(X, t) for m in members(trees)]}


def predict(b, X):
    X = X[b["columns"]].fillna(b["fill"])
    return np.mean([m.predict_proba(X)[:, 1] for m in b["models"]], axis=0)


folds = list(StratifiedKFold(5, shuffle=True, random_state=7).split(d, y))

# Are income and race needed at all?
for drop in ((), ("race", "income")):
    X = features(d, drop)
    p = np.zeros(len(y))
    for tr, te in folds:
        p[te] = predict(fit(X.iloc[tr], y[tr], trees=False), X.iloc[te])
    print("drop", drop, "auc", round(roc_auc_score(y, p), 4), flush=True)
    if drop:
        with_drop = roc_auc_score(y, p)
    else:
        with_all = roc_auc_score(y, p)
DROP = ("race", "income") if with_all - with_drop < 0.003 else ()
print("leaving out:", DROP)

X = features(d, DROP)
groups = {
    "Type of main illness": ["dzgroup", "dzclass"],
    "Cancer (none / yes / spread)": ["ca"],
    "Age": ["age"],
    "How sick on day 3 (overall score, pulse, pressure, breathing, temperature)": ["aps", "meanbp", "hrt", "resp", "temp"],
    "Blood, urine and oxygen tests": ["wblc", "pafi", "alb", "bili", "crea", "sod", "ph", "glucose", "bun", "urine"],
    "Coma score": ["scoma"],
    "Needing help with daily tasks": ["adlp", "adls", "adlsc"],
    "Other long-term illnesses": ["num.co", "diabetes", "dementia"],
    "Do-not-resuscitate order by day 3": ["dnr_by_day3"],
    "Days in hospital before joining the study": ["hday"],
    "Sex and years of schooling": ["sex", "edu"],
}
rng = np.random.default_rng(0)
p = np.zeros(len(y))
shuffled = {g: np.zeros(len(y)) for g in groups}
for tr, te in folds:
    b = fit(X.iloc[tr], y[tr])
    test = X.iloc[te]
    p[te] = predict(b, test)
    for g, names in groups.items():
        cols = [c for c in X.columns if c.split("=")[0] in names]
        mixed = test.copy()
        mixed[cols] = test[cols].values[rng.permutation(len(te))]
        shuffled[g][te] = predict(b, mixed)
auc = roc_auc_score(y, p)
print("FINAL auc", auc, "acc", accuracy_score(y, p > .5), "always-guess", max(y.mean(), 1 - y.mean()))
print("importance (drop in auc when scrambled)")
for g in sorted(groups, key=lambda g: roc_auc_score(y, shuffled[g])):
    print(f"  {auc - roc_auc_score(y, shuffled[g]):.4f}  {g}")
print("calibration: band, patients, average said, actually alive")
for lo in np.arange(0, 1, .1):
    s = (p >= lo) & (p < lo + .1)
    if s.any():
        print(f"  {lo:.1f} {s.sum()} {p[s].mean():.3f} {y[s].mean():.3f}")
sure = (p >= .8) | (p <= .2)
print("confident share", sure.mean(), "accuracy there", accuracy_score(y[sure], p[sure] > .5))
print("alive by illness", pd.Series(y).groupby(d.dzgroup).mean().round(2).to_dict())
print("alive by age", pd.Series(y).groupby(pd.cut(d.age, [0, 50, 65, 80, 120])).mean().round(2).to_dict())
print("alive by cancer", pd.Series(y).groupby(d.ca).mean().round(2).to_dict())

final = fit(X, y)
final["drop"] = DROP
joblib.dump(final, "model.joblib", compress=3)
