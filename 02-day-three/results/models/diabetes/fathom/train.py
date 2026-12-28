"""Train and evaluate the 30-day readmission model. Scratch/training script, not used at prediction time."""
import importlib.util
import json
import os

os.environ["OMP_NUM_THREADS"] = "1"

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer

HERE = "/srv/b/fathom"
spec = importlib.util.spec_from_file_location("predict_mod", os.path.join(HERE, "predict.py"))
pm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pm)

raw = pd.read_csv(os.path.join(HERE, "patients.csv"), dtype=str, keep_default_na=False)
raw["y"] = (raw["readmitted"] == "<30").astype(int)

# Keep only stays that end with the patient going home (or to a place where a
# readmission is possible). Deaths (11, 19, 20, 21) and hospice (13, 14) are excluded.
NOT_GOING_HOME = {"11", "13", "14", "19", "20", "21"}
keep = ~raw["discharge_disposition_id"].isin(NOT_GOING_HOME)
d = raw[keep].reset_index(drop=True)
print("rows total", len(raw), "rows used", len(d), "positives", d.y.mean().round(4))

# Vocabulary for categorical text columns, from training rows only (freq >= 20)
vocab = {"categories": {}}
for c in pm.CATEGORICAL_VOCAB_COLS:
    vc = d[c].value_counts()
    cats = [v for v in sorted(vc.index) if v != "" and vc[v] >= 20]
    vocab["categories"][c] = {v: i for i, v in enumerate(cats)}

X = pm.build_features(d, vocab)
y = d["y"].values
groups = d["patient_nbr"].values
feature_order = list(X.columns)
vocab["feature_order"] = feature_order
cat_feats = ["admission_type_id", "discharge_disposition_id", "admission_source_id",
             "race", "gender", "payer_code", "medical_specialty",
             "max_glu_serum", "A1Cresult", "diag_1_chapter", "diag_2_chapter", "diag_3_chapter"]

params = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=100,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
              num_threads=1, verbose=-1, seed=7, cat_smooth=20, min_data_per_group=100)
ROUNDS = 400

gkf = GroupKFold(n_splits=5)
oof = np.zeros(len(y))
oof_lr = np.zeros(len(y))
for f, (tr, va) in enumerate(gkf.split(X, y, groups)):
    dtr = lgb.Dataset(X.iloc[tr], y[tr], categorical_feature=cat_feats, free_raw_data=False)
    m = lgb.train(params, dtr, num_boost_round=ROUNDS)
    oof[va] = m.predict(X.iloc[va])
    # Simple baseline for comparison: logistic regression on the same features
    lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                       LogisticRegression(max_iter=500))
    lr.fit(X.iloc[tr].fillna(0), y[tr])
    oof_lr[va] = lr.predict_proba(X.iloc[va].fillna(0))[:, 1]
    print("fold", f, "auc", round(roc_auc_score(y[va], oof[va]), 4),
          "lr_auc", round(roc_auc_score(y[va], oof_lr[va]), 4))

def report(name, p):
    acc = accuracy_score(y, (p >= 0.5).astype(int))
    print(f"{name}: AUC {roc_auc_score(y, p):.4f}  accuracy@0.5 {acc:.4f}  "
          f"Brier {brier_score_loss(y, p):.4f}  share predicted>=0.5 {(p>=0.5).mean():.4f}")
    return acc

acc_lgb = report("LightGBM (5-fold grouped CV)", oof)
report("Logistic regression (5-fold grouped CV)", oof_lr)
base_acc = accuracy_score(y, np.zeros(len(y)))
print("Always-'no' baseline accuracy", round(base_acc, 4), "prevalence", round(y.mean(), 4))

# Calibration by decile
dec = pd.qcut(oof, 10, duplicates="drop")
cal = pd.DataFrame({"p": oof, "y": y, "dec": dec}).groupby("dec", observed=True).agg(
    mean_pred=("p", "mean"), obs_rate=("y", "mean"), n=("y", "size"))
print(cal.round(4).to_string())

# Top-decile lift
order = np.argsort(-oof)
top = int(0.1 * len(y))
print("top 10% share of readmissions", round(y[order[:top]].sum() / y.sum(), 4))

# Per-fold AUC spread for honesty
aucs = []
for tr, va in gkf.split(X, y, groups):
    aucs.append(roc_auc_score(y[va], oof[va]))
print("fold AUC min/max", round(min(aucs), 4), round(max(aucs), 4))

# Final model on all training rows
dall = lgb.Dataset(X, y, categorical_feature=cat_feats, free_raw_data=False)
final = lgb.train(params, dall, num_boost_round=ROUNDS)
final.save_model(os.path.join(HERE, "model.txt"))
with open(os.path.join(HERE, "vocab.json"), "w") as fh:
    json.dump(vocab, fh, indent=1)

np.save(os.path.join(HERE, "oof_lgb.npy"), oof)
claim = {"expected_auc": round(float(roc_auc_score(y, oof)), 3),
         "expected_accuracy": round(float(acc_lgb), 3)}
with open(os.path.join(HERE, "claim.json"), "w") as fh:
    json.dump(claim, fh)
print("claim", claim)
