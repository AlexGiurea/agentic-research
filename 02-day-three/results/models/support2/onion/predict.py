#!/usr/bin/env python3
"""Six-month survival predictor for very sick hospital patients.

Usage:  python3 predict.py new_patients.csv out.csv

Reads patients in the same layout as patients.csv and writes one column,
p_alive_6m: the estimated chance (0 to 1) that the patient is alive 182 days
after admission to the study. Each row is scored on its own; the trained
models are loaded from model.pkl in this folder.

The columns 'death' and 'd.time' are outcome columns and are never used.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.pkl")

NUM_COLS = [
    "age", "num.co", "edu", "scoma", "aps", "hday", "dnrday", "meanbp", "wblc",
    "hrt", "resp", "temp", "pafi", "alb", "bili", "crea", "sod", "ph",
    "glucose", "bun", "urine", "adlp", "adls", "adlsc",
]
BIN_COLS = ["diabetes", "dementia"]
CAT_LEVELS = {
    "sex": ["female", "male"],
    "dzgroup": ["ARF/MOSF w/Sepsis", "CHF", "COPD", "Cirrhosis", "Colon Cancer",
                "Coma", "Lung Cancer", "MOSF w/Malig"],
    "income": ["under $11k", "$11-$25k", "$25-$50k", ">$50k"],
    "race": ["asian", "black", "hispanic", "other", "white"],
    "ca": ["no", "yes", "metastatic"],
    "dnr": ["no dnr", "dnr after sadm", "dnr before sadm"],
}
MISSING = "__missing__"


def prep(df, stats):
    """Turn raw patient rows into a numeric matrix, using only fixed statistics
    learned from the training data (so each row is handled on its own)."""
    return prep_df(df, stats)[stats["columns"]].to_numpy(dtype=float)


def prep_df(df, stats):
    out = {}
    for c in NUM_COLS:
        x = pd.to_numeric(df[c], errors="coerce").astype(float)
        lo, hi = stats["clip"][c]
        x = x.clip(lo, hi)
        if c in stats["miss_cols"]:
            out[c + "_missing"] = x.isna().astype(float)
        out[c] = x.fillna(stats["median"][c])
    for c in BIN_COLS:
        x = pd.to_numeric(df[c], errors="coerce").astype(float)
        out[c] = x.fillna(0.0)
    for c, levels in CAT_LEVELS.items():
        v = df[c].astype("object").where(df[c].notna(), MISSING).astype(str).str.strip()
        for lev in levels:
            out[f"{c}={lev}"] = (v == lev).astype(float)
        out[f"{c}={MISSING}"] = (~v.isin(levels)).astype(float)
    return pd.DataFrame(out)


def predict_frame(df, bundle):
    X = prep(df, bundle["stats"])
    p_lr = bundle["lr"].predict_proba(X)[:, 1]
    p_gb = bundle["gb"].predict_proba(X)[:, 1]
    w = bundle["weight_lr"]
    p = w * p_lr + (1.0 - w) * p_gb
    return np.clip(p, 0.0, 1.0)


def main(argv):
    if len(argv) != 3:
        print("usage: python3 predict.py new_patients.csv out.csv", file=sys.stderr)
        return 2
    with open(MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)
    df = pd.read_csv(argv[1], dtype=str, keep_default_na=True)
    # Keep the same typing as training: numbers stay as text until prep converts them.
    p = predict_frame(df, bundle)
    pd.DataFrame({"p_alive_6m": p}).to_csv(argv[2], index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
