#!/usr/bin/env python3
"""Predict the chance that a hospital patient is alive 6 months (182 days) after arrival.

Usage:  python3 predict.py new_patients.csv out.csv

Reads the patient rows, uses only the information that is known by day 3 of the
stay (see report.md), and writes one column, p_alive_6m, one row per patient in
the same order.  Each row is scored on its own.  The model is a logistic
regression whose coefficients are stored in model.json next to this file.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(HERE, "model.json")

NUM_COLS = [
    "age", "long_term_conditions", "home_medicines", "earlier_stay_days",
    "pulse_d1", "pulse_d3", "breaths_d1", "breaths_d3", "upper_pressure_d3",
    "fever_days_d1_d3", "lactate_d3", "egfr_d3", "albumin_d3", "haemoglobin_d3",
    "crp_d3", "troponin_d1", "falls_last_year", "weight_kg", "nutrition_score",
]
# Skewed lab values, entered on a log scale.
LOG_COLS = ["crp_d3", "troponin_d1"]
YES_NO_COLS = {"walks_unaided": "walks", "confused_d3": "confused"}
CATEGORIES = {
    "arrival": ["emergency", "other hospital", "planned"],
    "main_problem": ["advanced cancer", "heart failure", "kidney failure", "liver failure",
                     "major bleeding", "pneumonia", "sepsis", "stroke"],
    "lives": ["alone", "care home", "with others"],
    "oxygen_d3": ["high flow", "mask", "nasal tube", "none"],
}


def _text(df, col):
    s = df[col] if col in df.columns else pd.Series([np.nan] * len(df), index=df.index)
    return s.astype("object").where(s.notna(), None).map(
        lambda v: None if v is None else str(v).strip().lower())


def build_features(df):
    """Turn raw patient rows into the numeric feature table used by the model."""
    out = {}
    for col in NUM_COLS:
        v = pd.to_numeric(df[col], errors="coerce") if col in df.columns else pd.Series(np.nan, index=df.index)
        v = v.astype(float)
        if col in LOG_COLS:
            v = np.log1p(v.clip(lower=0))
        out[col] = v.values
    for col, name in YES_NO_COLS.items():
        t = _text(df, col)
        out[name] = t.map({"yes": 1.0, "no": 0.0}).astype(float).values
    out["male"] = _text(df, "sex").map({"m": 1.0, "f": 0.0}).astype(float).values
    for col, levels in CATEGORIES.items():
        t = _text(df, col)
        for lev in levels:
            out[f"{col}={lev}"] = (t == lev).astype(float).values
        if col == "lives":
            out["lives=missing"] = t.isna().astype(float).values
    return pd.DataFrame(out, index=df.index)


def predict_frame(df, model):
    feats = build_features(df)
    names = model["features"]
    X = feats.reindex(columns=names).astype(float).values
    X = np.where(np.isnan(X), np.array(model["medians"]), X)
    Z = (X - np.array(model["means"])) / np.array(model["scales"])
    z = Z @ np.array(model["coef"]) + model["intercept"]
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def main(argv):
    if len(argv) != 3:
        print("usage: python3 predict.py new_patients.csv out.csv", file=sys.stderr)
        return 2
    with open(MODEL_FILE) as fh:
        model = json.load(fh)
    df = pd.read_csv(argv[1], dtype=str, keep_default_na=True)
    p = predict_frame(df, model)
    pd.DataFrame({"p_alive_6m": np.round(p, 6)}).to_csv(argv[2], index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
