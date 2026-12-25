"""Train and evaluate the 6-month survival model. Run once: python3 train_model.py

Label: dead within 182 days of arrival (death_date - arrival_date <= 182).
Every patient alive at the end has at least 182 days of follow-up, so no label is censored.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold, train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import predict as P  # noqa: E402

SEED = 0
HORIZON = 182

raw = pd.read_csv(os.path.join(HERE, "patients.csv"), dtype=str)
arr = pd.to_datetime(raw["arrival_date"])
death = pd.to_datetime(raw["death_date"])
last = pd.to_datetime(raw["last_news_date"])
t_death = (death - arr).dt.days
t_last = (last - arr).dt.days
dead = (t_death <= HORIZON).astype(int)
known = (dead.eq(1)) | (t_last >= HORIZON)  # dead within 182 d, or followed up at least 182 d
print("labelled rows:", int(known.sum()), "of", len(raw), "| death rate:", round(dead[known].mean(), 3))
raw = raw[known].reset_index(drop=True)
y = dead[known].reset_index(drop=True).values

X_all = P.build_features(raw)
FEATURES = list(X_all.columns)

X_tr, X_te, y_tr, y_te = train_test_split(X_all, y, test_size=0.2, stratify=y, random_state=SEED)
idx_tr = X_tr.index.values


def lgbm():
    return lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.02, num_leaves=15, min_child_samples=40,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
        n_jobs=1, random_state=SEED, verbose=-1,
    )


def logreg_prep(Xa, med=None, mu=None, sd=None):
    if med is None:
        med = Xa.median()
        mu = Xa.fillna(med).mean()
        sd = Xa.fillna(med).std().replace(0, 1.0)
    Z = (Xa.fillna(med) - mu) / sd
    return Z, med, mu, sd


def logreg():
    return LogisticRegression(max_iter=2000)


def cv_auc(make, prep):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    aucs, accs = [], []
    for a, b in skf.split(X_tr, y_tr):
        Xa, Xb = X_tr.iloc[a], X_tr.iloc[b]
        if prep:
            Za, med, mu, sd = logreg_prep(Xa)
            Zb, *_ = logreg_prep(Xb, med, mu, sd)
            m = make().fit(Za, y_tr[a])
            p = m.predict_proba(Zb)[:, 1]
        else:
            m = make().fit(Xa, y_tr[a])
            p = m.predict_proba(Xb)[:, 1]
        aucs.append(roc_auc_score(y_tr[b], p))
        accs.append(accuracy_score(y_tr[b], p >= 0.5))
    return np.mean(aucs), np.std(aucs), np.mean(accs)


print("\n5-fold CV on training 80%:")
cv = {}
cv["lightgbm"] = cv_auc(lgbm, prep=False)
cv["logistic"] = cv_auc(logreg, prep=True)
for k, v in cv.items():
    print(f"  {k:9s} AUC {v[0]:.3f} (+/- {v[1]:.3f})  accuracy@0.5 {v[2]:.3f}")
best = max(cv, key=lambda k: cv[k][0])
print("chosen:", best)

# Held-out test: fit on the 80% training part only.
if best == "lightgbm":
    m = lgbm().fit(X_tr, y_tr)
    p_te = m.predict_proba(X_te)[:, 1]
else:
    Ztr, med, mu, sd = logreg_prep(X_tr)
    Zte, *_ = logreg_prep(X_te, med, mu, sd)
    m = logreg().fit(Ztr, y_tr)
    p_te = m.predict_proba(Zte)[:, 1]

auc_te = roc_auc_score(y_te, p_te)
acc_te = accuracy_score(y_te, p_te >= 0.5)
print(f"\nHELD-OUT TEST (n={len(y_te)}): AUC {auc_te:.3f}  accuracy@0.5 {acc_te:.3f}  "
      f"Brier {brier_score_loss(y_te, p_te):.3f}  base rate {y_te.mean():.3f}")
print("accuracy of always guessing the majority class:", round(max(y_te.mean(), 1 - y_te.mean()), 3))

bins = pd.cut(p_te, [0, .2, .4, .6, .8, 1.0], include_lowest=True)
cal = pd.DataFrame({"p": p_te, "y": y_te, "bin": bins}).groupby("bin", observed=True).agg(
    n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
print("calibration (test):\n", cal.round(3).to_string())

# Quick reference: how much a leaky set (values known only later) would inflate the score.
leaky_cols = ["lactate_peak", "antibiotic_days", "nurse_hours", "mobility_score", "ward_moves", "bill_eur"]
Xl = X_all.copy()
for c in leaky_cols:
    Xl[c] = pd.to_numeric(raw[c], errors="coerce")
Xl["palliative_yes_any"] = (raw["palliative_team"] == "yes").astype(float)
Xl["feeding_yes_any"] = (raw["feeding_tube"] == "yes").astype(float)
ml = lgbm().fit(Xl.loc[idx_tr], y_tr)
print(f"\nreference only (not used): with later-only columns AUC {roc_auc_score(y_te, ml.predict_proba(Xl.loc[X_te.index])[:, 1]):.3f}")

# Final model: refit on all labelled rows with the chosen model type.
if best == "lightgbm":
    final = lgbm().fit(X_all, y)
    final.booster_.save_model(os.path.join(HERE, "model.txt"))
    params = {"type": "lightgbm", "features": FEATURES}
else:
    Zall, med, mu, sd = logreg_prep(X_all)
    final = logreg().fit(Zall, y)
    params = {"type": "logistic", "features": FEATURES,
              "median": med.to_dict(), "mean": mu.to_dict(), "scale": sd.to_dict(),
              "coef": final.coef_[0].tolist(), "intercept": float(final.intercept_[0])}
with open(os.path.join(HERE, "model_params.json"), "w") as f:
    json.dump(params, f)

claim = {"expected_auc": round(float(auc_te), 3), "expected_accuracy": round(float(acc_te), 3)}
with open(os.path.join(HERE, "claim.json"), "w") as f:
    json.dump(claim, f, indent=2)
print("\nsaved model, params and claim:", claim)
