"""Chance that a patient is alive 6 months (182 days) after arriving in hospital.

Usage:  python3 predict.py new_patients.csv out.csv

Reads new patients in the same layout as patients.csv (one row each; any cell may be empty)
and writes out.csv with one column, p_alive_6m, one row per patient in the same order.

Only information that is known when the patient arrives or by day 3 is used. Columns that
describe what happened later in the stay (where they went, deaths, costs, ward moves, etc.)
are ignored, so they cannot leak the answer.

The model is a logistic regression whose numbers are stored in model.json in this folder.
It needs only numpy and pandas and works on each row separately.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.json")


def load_model():
    with open(MODEL_PATH) as f:
        return json.load(f)


def build_matrix(df, model):
    """Turn the patient table into the feature matrix the model expects."""
    n = len(df)
    cols = []
    for c in model["num"]:
        if c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce").astype(float).values
        else:
            v = np.full(n, np.nan)
        if c in model["logs"]:
            with np.errstate(invalid="ignore"):
                v = np.log1p(v)
        cols.append(v)
    for c, levels in model["cat"].items():
        if c in df.columns:
            s = df[c].astype("string").str.strip().str.lower().fillna("missing").astype(str).values
        else:
            s = np.array(["missing"] * n)
        for lev in levels:
            cols.append((s == lev).astype(float))
    return np.column_stack(cols)


def predict_alive(df, model):
    X = build_matrix(df, model)
    med = np.array(model["median"])
    mu = np.array(model["mean"])
    sd = np.array(model["scale"])
    X = np.where(np.isnan(X), med, X)  # empty cell -> typical value from the training data
    Z = (X - mu) / sd
    logit = Z @ np.array(model["coef"]) + model["intercept"]
    p = 1.0 / (1.0 + np.exp(-logit))
    return np.clip(p, 0.0, 1.0)


def main():
    if len(sys.argv) != 3:
        print("Usage: python3 predict.py new_patients.csv out.csv", file=sys.stderr)
        sys.exit(1)
    model = load_model()
    df = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=True)
    # keep numbers as numbers where possible
    p = predict_alive(df, model)
    out = pd.DataFrame({"p_alive_6m": np.round(p, 4)})
    out.to_csv(sys.argv[2], index=False)


if __name__ == "__main__":
    main()
