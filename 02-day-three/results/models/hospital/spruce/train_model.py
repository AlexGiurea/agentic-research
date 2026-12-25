#!/usr/bin/env python3
"""Train the six-month survival model on patients.csv and save model.json.

Run once from this folder:  python3 train_model.py
Outcome: died within 182 days of arrival (1) or alive (0).
All 6000 patients have a known six-month status, so no rows are dropped.
"""
import json
import warnings
import os
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

HERE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE_DIR)
from predict import build_features, align, predict_alive, HERE, MODEL_FILE

df = pd.read_csv(os.path.join(HERE, "patients.csv"))
died = (pd.to_datetime(df["death_date"]) - pd.to_datetime(df["arrival_date"])).dt.days
y = (died <= 182).astype(int).values
X = build_features(df)
features = list(X.columns)
C_REG = 0.5
warnings.filterwarnings("ignore", category=FutureWarning)


def fit(Xtr, ytr):
    imp = SimpleImputer(strategy="median").fit(Xtr)
    Xi = imp.transform(Xtr)
    sc = StandardScaler().fit(Xi)
    lr = LogisticRegression(C=C_REG, max_iter=5000).fit(sc.transform(Xi), ytr)
    return imp, sc, lr


def predict_fit(m, Xte):
    imp, sc, lr = m
    return lr.predict_proba(sc.transform(imp.transform(Xte)))[:, 1]


# Honest check: 5-fold cross-validation.
oof = np.zeros(len(y))
for tr, te in StratifiedKFold(5, shuffle=True, random_state=1).split(X, y):
    m = fit(X.iloc[tr], y[tr])
    oof[te] = predict_fit(m, X.iloc[te])
p_alive_oof = 1 - oof
y_alive = 1 - y
auc = roc_auc_score(y_alive, p_alive_oof)
acc = accuracy_score(y_alive, p_alive_oof >= 0.5)
print(f"5-fold CV  AUC {auc:.4f}  accuracy@50% {acc:.4f}  Brier {brier_score_loss(y_alive, p_alive_oof):.4f}")

# Time check: train on 2021-2022 arrivals, test on 2023-2024.
arr = pd.to_datetime(df["arrival_date"])
tr_mask = (arr < "2023-01-01").values
m = fit(X[tr_mask], y[tr_mask])
pt = 1 - predict_fit(m, X[~tr_mask])
print(f"Later-patients test (n={(~tr_mask).sum()}): AUC {roc_auc_score(1 - y[~tr_mask], pt):.4f}  "
      f"accuracy@50% {accuracy_score(1 - y[~tr_mask], pt >= 0.5):.4f}")

# Final model on everyone.
imp, sc, lr = fit(X, y)
coef = lr.coef_[0]
model = {
    "features": features,
    "medians": [float(v) for v in imp.statistics_],
    "means": [float(v) for v in sc.mean_],
    "scales": [float(v) for v in sc.scale_],
    "coef": [float(v) for v in coef],
    "intercept": float(lr.intercept_[0]),
    "cv_auc": round(float(auc), 4),
    "cv_accuracy": round(float(acc), 4),
}
with open(MODEL_FILE, "w") as f:
    json.dump(model, f, indent=1)

# Check the saved file reproduces the in-sample predictions.
saved = predict_alive(df, json.load(open(MODEL_FILE)))
direct = 1 - predict_fit((imp, sc, lr), X)
print("max difference saved vs direct:", float(np.max(np.abs(saved - direct))))

# Strength of each factor: standardised coefficient, sorted.
rank = sorted(zip(features, coef, sc.scale_), key=lambda t: -abs(t[1]))
print("\nFactors ranked by strength (per 1 standard deviation; + = more likely to die):")
for name, b, s in rank:
    print(f"  {name:28s} {b:+.3f}")
