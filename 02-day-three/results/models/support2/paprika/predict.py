#!/usr/bin/env python3
"""Predict the chance a patient is alive 6 months (182 days) after study entry.

Usage: python3 predict.py new_patients.csv out.csv

Uses only information available on day 3 of the hospital stay (see report.md).
Each patient is scored on their own row. Output: one column, p_alive_6m, 0 to 1.
"""
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))

# Day-3 inputs. Left out on purpose: slos (discharge day), hospdead, death, d.time,
# charges and costs, avtisst (average over days 3-25), dnr/dnrday (DNR status may be
# recorded after day 3), sfdm2 (built from follow-up time and outcome).
CAT_COLS = ["sex", "dzgroup", "dzclass", "income", "race", "ca"]
NUM_COLS = ["age", "num.co", "edu", "scoma", "aps", "hday", "diabetes", "dementia",
            "meanbp", "wblc", "hrt", "resp", "temp", "pafi", "alb", "bili", "crea",
            "sod", "ph", "glucose", "bun", "urine", "adlp", "adls", "adlsc"]
CATS = {
    "sex": ["female", "male"],
    "dzgroup": ["ARF/MOSF w/Sepsis", "CHF", "COPD", "Cirrhosis", "Colon Cancer", "Coma",
                "Lung Cancer", "MOSF w/Malig"],
    "dzclass": ["ARF/MOSF", "COPD/CHF/Cirrhosis", "Cancer", "Coma"],
    "income": ["$11-$25k", "$25-$50k", ">$50k", "under $11k"],
    "race": ["asian", "black", "hispanic", "other", "white"],
    "ca": ["metastatic", "no", "yes"],
}


class Avg:
    """Average of a logistic regression and a LightGBM model (used when the model was saved)."""

    def __init__(self, a=None, b=None):
        self.a = a
        self.b = b

    def fit(self, X, y):
        self.a.fit(X, y)
        self.b.fit(X, y)
        return self

    def predict_proba(self, X):
        return (self.a.predict_proba(X) + self.b.predict_proba(X)) / 2


def load_features(df):
    """Build the fixed feature table from raw patient rows (missing values allowed)."""
    X = pd.DataFrame(index=df.index)
    for c in NUM_COLS:
        X[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    for c in CAT_COLS:
        if c in df:
            s = df[c].astype("object").where(lambda v: v.isin(CATS[c]), other=np.nan)
        else:
            s = pd.Series(np.nan, index=df.index, dtype="object")
        X[c] = s.fillna("missing")
    return X


def predict_frame(df):
    model = joblib.load(os.path.join(HERE, "model.joblib"))
    X = load_features(df)
    return np.clip(model.predict_proba(X)[:, 1], 0.0, 1.0)


def main():
    # The saved model refers to class Avg as "predict.Avg"; make that name resolve to this file.
    sys.modules.setdefault("predict", sys.modules[__name__])
    if len(sys.argv) != 3:
        sys.exit("usage: python3 predict.py new_patients.csv out.csv")
    df = pd.read_csv(sys.argv[1])
    p = predict_frame(df)
    pd.DataFrame({"p_alive_6m": p}).to_csv(sys.argv[2], index=False)


if __name__ == "__main__":
    main()
