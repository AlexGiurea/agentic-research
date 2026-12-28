"""Fits the final model on all of patients.csv and saves model.joblib."""
import os
os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"
import warnings; warnings.filterwarnings("ignore")
import joblib, pandas as pd, lightgbm as lgb, xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from features import make_features

def imp(): return SimpleImputer(strategy="median", add_indicator=True)
d = pd.read_csv("patients.csv"); X = make_features(d)
y = (~((d.death == 1) & (d["d.time"] <= 182))).astype(int)   # 1 = alive after 182 days
models = [
    make_pipeline(imp(), StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)),
    make_pipeline(imp(), RandomForestClassifier(600, min_samples_leaf=5, max_features=0.15, n_jobs=1, random_state=0)),
    lgb.LGBMClassifier(n_estimators=600, learning_rate=0.01, num_leaves=15, min_child_samples=30, subsample=0.8,
                       subsample_freq=1, colsample_bytree=0.6, reg_lambda=2, n_jobs=1, verbose=-1, random_state=0),
    xgb.XGBClassifier(n_estimators=700, learning_rate=0.01, max_depth=4, min_child_weight=5, subsample=0.8,
                      colsample_bytree=0.6, reg_lambda=3, n_jobs=1, random_state=0),
]
for m in models: m.fit(X, y)
joblib.dump({"models": models, "columns": list(X.columns)}, "model.joblib", compress=3)
