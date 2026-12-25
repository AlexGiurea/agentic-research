import os, warnings; os.environ["OMP_NUM_THREADS"] = "1"; warnings.filterwarnings("ignore")
import json, numpy as np, pandas as pd, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss, log_loss
import lightgbm as lgb, xgboost as xgb
from features import build

d = pd.read_csv("patients.csv")
arr = pd.to_datetime(d.arrival_date); died = pd.to_datetime(d.death_date)
y = (~((died - arr).dt.days <= 182)).astype(int).values
X = build(d)

def logit():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(C=0.1, max_iter=5000))
models = {
  "logistic": logit(),
  "lightgbm": lgb.LGBMClassifier(n_estimators=350, learning_rate=0.015, num_leaves=7, min_child_samples=60,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5, n_jobs=1, verbose=-1, random_state=0),
  "xgboost": xgb.XGBClassifier(n_estimators=400, learning_rate=0.02, max_depth=3, min_child_weight=10,
        subsample=0.8, colsample_bytree=0.7, reg_lambda=5, n_jobs=1, random_state=0),
  "forest": make_pipeline(SimpleImputer(strategy="median"),
        ExtraTreesClassifier(n_estimators=400, min_samples_leaf=8, max_features=0.4, n_jobs=1, random_state=0)),
}
def score(name, t, p):
    print(f"{name:14s} auc {roc_auc_score(t,p):.4f} acc {accuracy_score(t,p>=.5):.4f} brier {brier_score_loss(t,p):.4f} ll {log_loss(t,p):.4f}")

print("--- 5-fold x 3")
oof = {k: 0 for k in models}
for s in range(3):
    cv = StratifiedKFold(5, shuffle=True, random_state=s)
    for k, m in models.items():
        oof[k] = oof[k] + cross_val_predict(m, X, y, cv=cv, method="predict_proba")[:, 1] / 3
for k in models: score(k, y, oof[k])
blend = oof["logistic"]  # the simplest model was also the best, so it is the one used

print("--- later patients: train before 2023, test 2023 on")
old = (arr < "2023-01-01").values
for k in ["logistic", "lightgbm", "xgboost"]:
    score(k, y[~old], models[k].fit(X[old], y[old]).predict_proba(X[~old])[:, 1])

print("--- calibration (predicted vs actual, out of fold)")
q = pd.qcut(blend, 10, labels=False)
print(pd.DataFrame({"pred": blend, "actual": y, "g": q}).groupby("g").mean().round(3).to_string())

joblib.dump(models["logistic"].fit(X, y), "model.joblib", compress=3)

# What matters: hide one group of facts (shuffle it) in the 2023 test patients and see how much AUC drops
m = logit().fit(X[old], y[old])
pred = lambda Z: m.predict_proba(Z)[:, 1]
Xt, yt = X[~old].reset_index(drop=True), y[~old]
base = roc_auc_score(yt, pred(Xt))
names = {c: c.split("=")[0] for c in X.columns}
for c in ["pulse", "breaths"]:
    names[c + "_d1"] = names[c + "_d3"] = c
rng = np.random.default_rng(0); drop = {}
for g in sorted(set(names.values())):
    cols = [c for c in X.columns if names[c] == g]
    vals = []
    for _ in range(10):
        Z = Xt.copy(); Z[cols] = Xt[cols].values[rng.permutation(len(Xt))]
        vals.append(base - roc_auc_score(yt, pred(Z)))
    drop[g] = np.mean(vals)
print("--- importance (AUC drop)")
for g, v in sorted(drop.items(), key=lambda t: -t[1]): print(f"{g:24s}{v:.4f}")

print("--- share alive at six months")
print("overall", y.mean().round(3))
def t(name, s): print(pd.DataFrame({"g": s, "y": y}).groupby("g", observed=True).y.agg(["mean", "size"]).round(3).to_string(), "\n")
t("age", pd.cut(d.age, [0, 59, 69, 79, 89, 200]))
for c in ["main_problem", "walks_unaided", "confused_d3", "oxygen_d3", "lives", "sex", "arrival"]: t(c, d[c])
for c in ["albumin_d3", "lactate_d3", "egfr_d3", "upper_pressure_d3", "long_term_conditions", "earlier_stay_days"]:
    t(c, pd.qcut(d[c], 4, duplicates="drop"))
for c in ["palliative_team_by_d3", "feeding_tube_by_d3"]: t(c, X[c])
