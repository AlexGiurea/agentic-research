"""Train the 30-day readmission model on patients.csv and save model.pkl.

Run from this folder:  python3 build_model.py
Prints cross-validation results (split by patient, so no patient is in both
training and test folds) and the main factors behind the predictions.
"""
import json
import os
import pickle
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

import predict as P

t0 = time.time()
raw = pd.read_csv(os.path.join(HERE, "patients.csv"), dtype=str, keep_default_na=False)
y = (raw["readmitted"].str.strip() == "<30").astype(int).values
groups = raw["patient_nbr"].values
print(f"rows={len(raw)} patients={raw['patient_nbr'].nunique()} back_within_30d={y.mean():.4f}")

# Pass 1: find the category levels from the training data.
X0 = P.build_features(raw, {"levels": None, "features": None})
levels = {}
for c in P.CODED_CATS:
    vals = X0[c].dropna().astype(str)
    if c == "medical_specialty":
        levels[c] = vals.value_counts().head(40).index.tolist() + ["other"]
    else:
        levels[c] = sorted(vals.unique().tolist())
enc = {"levels": levels, "features": list(X0.columns)}
X = P.build_features(raw, enc)
print(f"features={X.shape[1]}")

params = dict(
    n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=200,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    n_jobs=1, verbose=-1, random_state=0,
)

# Patient-grouped cross-validation.
oof = np.zeros(len(y))
fold_auc, fold_acc, fold_brier = [], [], []
for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, groups), 1):
    m = lgb.LGBMClassifier(**params)
    m.fit(X.iloc[tr], y[tr])
    p = m.predict_proba(X.iloc[te])[:, 1]
    oof[te] = p
    auc = roc_auc_score(y[te], p)
    acc = accuracy_score(y[te], (p >= 0.5).astype(int))
    br = brier_score_loss(y[te], p)
    fold_auc.append(auc); fold_acc.append(acc); fold_brier.append(br)
    print(f"fold {k}: AUC={auc:.4f} accuracy@0.5={acc:.4f} brier={br:.4f} "
          f"share_predicted_over_50%={np.mean(p >= 0.5):.4f}")

base_acc = 1 - y.mean()
print(f"CV mean AUC={np.mean(fold_auc):.4f} (sd {np.std(fold_auc):.4f})")
print(f"CV mean accuracy@0.5={np.mean(fold_acc):.4f}  all-'no' baseline accuracy={base_acc:.4f}")
print(f"CV mean Brier={np.mean(fold_brier):.4f}  mean predicted={oof.mean():.4f} actual={y.mean():.4f}")
print(f"pooled OOF AUC={roc_auc_score(y, oof):.4f}")

# Simple one-factor comparison for context.
print(f"AUC using number_inpatient alone={roc_auc_score(y, X['number_inpatient'].fillna(0)):.4f}")

# Final model on all rows.
final = lgb.LGBMClassifier(**params)
final.fit(X, y)
with open(os.path.join(HERE, "model.pkl"), "wb") as fh:
    pickle.dump({"model": final, "enc": enc}, fh)

# Which factors matter most: average size of each factor's push on the prediction (log-odds).
rng = np.random.RandomState(0)
idx = rng.choice(len(X), size=min(8000, len(X)), replace=False)
contrib = final.predict(X.iloc[idx], pred_contrib=True)
mean_abs = np.abs(contrib[:, :-1]).mean(axis=0)
imp = pd.Series(mean_abs, index=X.columns).sort_values(ascending=False)
print("\nTop factors (mean absolute push on prediction, log-odds):")
print(imp.head(20).round(4).to_string())

# Plain readmission rates for the main factors.
def rate(col, label):
    s = pd.Series(y).groupby(tmp[col].values).agg(["mean", "size"])
    s = s.rename(columns={"mean": "rate_back_30d", "size": "stays"})
    print(f"\n{label}\n{s.round(4).to_string()}")

tmp = pd.DataFrame({"y": y})
tmp["prior_inpatient"] = pd.cut(X["number_inpatient"].fillna(0), [-1, 0, 1, 2, 100], labels=["0", "1", "2", "3+"])
tmp["prior_emergency"] = pd.cut(X["number_emergency"].fillna(0), [-1, 0, 1, 2, 100], labels=["0", "1", "2", "3+"])
tmp["age_group"] = X["age"].map(lambda a: f"{int(a - 5)}-{int(a + 5)}" if pd.notna(a) else "missing")
tmp["stay_days"] = pd.cut(X["time_in_hospital"], [0, 2, 4, 7, 14, 100], labels=["1-2", "3-4", "5-7", "8-14", "15+"])
tmp["diagnoses"] = pd.cut(X["number_diagnoses"], [-1, 3, 6, 9, 100], labels=["<=3", "4-6", "7-9", "10+"])
tmp["discharge_home"] = np.where(raw["discharge_disposition_id"].str.strip() == "1", "home", "other")
tmp["insulin"] = raw["insulin"].str.strip().values
tmp["med_change"] = raw["change"].str.strip().values
rate("prior_inpatient", "Prior inpatient visits in past year")
rate("prior_emergency", "Prior emergency visits in past year")
rate("age_group", "Age (10-year group, midpoint +/- 5)")
rate("stay_days", "Days in hospital this stay")
rate("diagnoses", "Number of diagnoses")
rate("discharge_home", "Discharged to home?")
rate("insulin", "Insulin status")
rate("med_change", "Diabetes medicine changed?")

summary = {
    "cv_auc_mean": float(np.mean(fold_auc)),
    "cv_auc_sd": float(np.std(fold_auc)),
    "cv_accuracy_at_0.5_mean": float(np.mean(fold_acc)),
    "all_no_baseline_accuracy": float(base_acc),
    "cv_brier_mean": float(np.mean(fold_brier)),
    "pooled_oof_auc": float(roc_auc_score(y, oof)),
    "rows": int(len(y)),
    "patients": int(raw["patient_nbr"].nunique()),
    "base_rate_back_30d": float(y.mean()),
    "top_factors": [[k, round(float(v), 4)] for k, v in imp.head(15).items()],
}
with open(os.path.join(HERE, "cv_summary.json"), "w") as fh:
    json.dump(summary, fh, indent=2)
print(f"\nsaved model.pkl, cv_summary.json  ({time.time() - t0:.0f}s)")
