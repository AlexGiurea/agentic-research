"""Predict the chance that a hospital patient is alive after 182 days.

Usage: python3 predict.py new_patients.csv out.csv

The model is trained from patients.csv in this folder (about 5 seconds on one core),
then each row of new_patients.csv is scored on its own. Only admission-time
information is used: outcome-type columns (death, d.time, hospdead, slos, costs,
charges, sfdm2, avtisst, dnrday, adlsc) are never used as inputs.
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import lightgbm as lgb

NUM = ["age", "num.co", "edu", "scoma", "aps", "hday", "meanbp", "wblc", "hrt", "resp", "temp",
       "pafi", "alb", "bili", "crea", "sod", "ph", "glucose", "bun", "urine", "adlp", "adls"]
CAT = ["sex", "dzgroup", "dzclass", "income", "race", "ca", "dnr", "diabetes", "dementia"]
ZERO_IS_MISSING = ["meanbp", "hrt", "resp", "wblc", "pafi", "alb", "bili", "bun", "glucose",
                   "urine", "crea"]


def clean(d):
    d = d.copy()
    for c in NUM + CAT:
        if c not in d.columns:
            d[c] = np.nan
    d = d[NUM + CAT].copy()
    for c in NUM:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in ZERO_IS_MISSING:
        d.loc[d[c] <= 0, c] = np.nan
    d.loc[d["temp"] < 20, "temp"] = np.nan
    d.loc[d["ph"] < 6.5, "ph"] = np.nan
    d["age"] = d["age"].clip(upper=100)
    for c in ["diabetes", "dementia"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)
    for c in CAT:
        if c not in ("diabetes", "dementia"):
            d[c] = d[c].astype("object").where(d[c].notna(), "missing")
    return d


def make_models():
    lr_pre = ColumnTransformer([
        ("n", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), NUM),
        ("c", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                            OneHotEncoder(handle_unknown="ignore")), CAT)])
    lr = make_pipeline(lr_pre, LogisticRegression(C=0.5, max_iter=2000))
    gb_pre = ColumnTransformer([
        ("n", SimpleImputer(strategy="median"), NUM),
        ("c", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False)), CAT)])
    gb = make_pipeline(gb_pre, lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.02, num_leaves=8, min_child_samples=40,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
        n_jobs=1, verbose=-1, random_state=0))
    return lr, gb


def train(path):
    df = pd.read_csv(path)
    y = 1 - ((df["death"] == 1) & (df["d.time"] <= 182)).astype(int)  # 1 = alive at 182 days
    X = clean(df)
    lr, gb = make_models()
    lr.fit(X, y)
    gb.fit(X, y)
    return lr, gb


def predict_proba(models, df):
    lr, gb = models
    X = clean(df)
    p = (lr.predict_proba(X)[:, 1] + gb.predict_proba(X)[:, 1]) / 2
    return np.clip(p, 0.0, 1.0)


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 predict.py new_patients.csv out.csv")
    new_path, out_path = sys.argv[1], sys.argv[2]
    models = train(os.path.join(HERE, "patients.csv"))
    new = pd.read_csv(new_path)
    p = predict_proba(models, new)
    pd.DataFrame({"p_alive_6m": np.round(p, 6)}).to_csv(out_path, index=False)


if __name__ == "__main__":
    main()
