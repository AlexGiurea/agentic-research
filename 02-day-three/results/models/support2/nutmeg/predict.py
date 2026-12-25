#!/usr/bin/env python3
"""Predict the chance a hospital patient is alive after 182 days.

Usage: python3 predict.py new_patients.csv out.csv

Loads model.pkl (saved by train.py in this folder) and writes one column,
p_alive_6m, one row per input patient, in the same order.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.pkl")

CAT_LEVELS = {
    "sex": ["female", "male"],
    "dzgroup": ["ARF/MOSF w/Sepsis", "CHF", "COPD", "Cirrhosis", "Colon Cancer",
                "Coma", "Lung Cancer", "MOSF w/Malig"],
    "dzclass": ["ARF/MOSF", "COPD/CHF/Cirrhosis", "Cancer", "Coma"],
    "income": ["$11-$25k", "$25-$50k", ">$50k", "under $11k"],
    "race": ["asian", "black", "hispanic", "other", "white"],
    "dnr": ["dnr after sadm", "dnr before sadm", "no dnr"],
    "ca": ["metastatic", "no", "yes"],
}
NUM_COLS = ["age", "num.co", "edu", "scoma", "aps", "hday", "diabetes", "dementia",
            "dnrday", "meanbp", "wblc", "hrt", "resp", "temp", "pafi", "alb", "bili",
            "crea", "sod", "ph", "glucose", "bun", "urine", "adlp", "adls", "adlsc"]
LABEL_COLS = ["death", "d.time"]  # outcome columns; never used as inputs


def featurize(raw):
    """Turn raw patient rows into the model's input matrix, row by row."""
    df = raw.drop(columns=[c for c in LABEL_COLS if c in raw.columns]).copy()
    for c in NUM_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = np.nan
    out = df[NUM_COLS].astype(float)
    out["dnrday_missing"] = out["dnrday"].isna().astype(float)
    out["adlp_missing"] = out["adlp"].isna().astype(float)
    for c, levels in CAT_LEVELS.items():
        vals = df[c] if c in df.columns else pd.Series([np.nan] * len(df), index=df.index)
        vals = vals.astype(object)
        for lev in levels:
            out[f"{c}_{lev}"] = (vals == lev).astype(float)
    return out


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 predict.py new_patients.csv out.csv")
    in_path, out_path = sys.argv[1], sys.argv[2]
    with open(MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)

    raw = pd.read_csv(in_path, dtype=str, keep_default_na=True)
    raw = raw.replace({"": np.nan})
    X = featurize(raw).reindex(columns=bundle["columns"])
    p_lr = bundle["logreg"].predict_proba(X.values)[:, 1]
    p_gb = bundle["lgb"].predict_proba(X)[:, 1]
    p = np.clip((p_lr + p_gb) / 2.0, 0.0, 1.0)
    pd.DataFrame({"p_alive_6m": p}).to_csv(out_path, index=False)


if __name__ == "__main__":
    main()
