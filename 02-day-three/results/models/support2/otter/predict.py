"""Predict the chance a hospital patient is alive 6 months (182 days) after
study entry, using only information available on day 3.

Usage: python3 predict.py new_patients.csv out.csv
"""
import os
import sys
import json

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

# Columns that are known on day 3 (or at admission). Everything else is either
# an outcome, a follow-up measure, a cost/stay total, or recorded after day 3
# (e.g. DNR orders, which can come later in the stay), and is NOT used.
NUMERIC = [
    "age", "num.co", "edu", "scoma", "hday", "aps", "diabetes", "dementia",
    "meanbp", "wblc", "hrt", "resp", "temp", "pafi", "alb", "bili", "crea",
    "sod", "ph", "glucose", "bun", "urine", "adlp", "adls",
]
CATEGORICAL = {
    "sex": ["female", "male"],
    "dzgroup": ["ARF/MOSF w/Sepsis", "CHF", "COPD", "Cirrhosis", "Colon Cancer",
                "Coma", "Lung Cancer", "MOSF w/Malig"],
    "income": ["under $11k", "$11-$25k", "$25-$50k", ">$50k"],
    "race": ["asian", "black", "hispanic", "other", "white"],
    "ca": ["no", "yes", "metastatic"],
}


def build_features(df):
    """Turn raw rows (patients.csv layout) into a numeric feature matrix.
    Missing values stay NaN (LightGBM handles them); missing columns are NaN."""
    out = {}
    for c in NUMERIC:
        if c in df.columns:
            out[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            out[c] = pd.Series(np.nan, index=df.index)
    for c, levels in CATEGORICAL.items():
        raw = df[c].astype("string") if c in df.columns else pd.Series(pd.NA, index=df.index, dtype="string")
        for lev in levels:
            out[f"{c}={lev}"] = (raw == lev).astype(float).where(raw.notna(), np.nan)
    X = pd.DataFrame(out, index=df.index)
    return X.astype(float)


def main():
    if len(sys.argv) != 3:
        print("usage: python3 predict.py new_patients.csv out.csv", file=sys.stderr)
        sys.exit(2)
    import lightgbm as lgb

    new = pd.read_csv(sys.argv[1], low_memory=False)
    booster = lgb.Booster(model_file=os.path.join(HERE, "model_lgb.txt"))
    X = build_features(new)
    p = booster.predict(X.values, num_threads=1)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    pd.DataFrame({"p_alive_6m": p}).to_csv(sys.argv[2], index=False)


if __name__ == "__main__":
    main()
