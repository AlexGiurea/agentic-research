#!/usr/bin/env python3
"""Predict the chance that a patient is alive six months (182 days) after arrival.

Usage:  python3 predict.py new_patients.csv out.csv

Reads the model settings saved in model.json (in the same folder as this file),
so it does not depend on the current working directory or on any other data.
Each patient is scored on their own row only.
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(HERE, "model.json")

CAT = ["sex", "arrival", "main_problem", "lives", "oxygen_d3", "confused_d3",
       "walks_unaided", "palliative_team", "feeding_tube"]
NUM = ["age", "long_term_conditions", "home_medicines", "earlier_stay_days",
       "pulse_d1", "pulse_d3", "breaths_d1", "breaths_d3", "upper_pressure_d3",
       "fever_days_d1_d3", "lactate_d3", "egfr_d3", "albumin_d3", "haemoglobin_d3",
       "crp_d3", "troponin_d1", "falls_last_year", "weight_kg", "nutrition_score"]
LOG_COLS = ["crp_d3", "troponin_d1", "lactate_d3", "earlier_stay_days", "falls_last_year"]
MISSING_FLAG_COLS = ["lactate_d3", "albumin_d3", "crp_d3", "nutrition_score", "lives", "home_medicines"]


def build_features(df):
    """Turn raw rows (as in patients.csv) into the model's numeric columns."""
    X = pd.DataFrame(index=df.index)
    for c in NUM:
        X[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    for c in LOG_COLS:
        X[c] = np.log1p(X[c].clip(lower=0))
    X["age_sq"] = ((X["age"] - 70) / 10) ** 2
    for c in MISSING_FLAG_COLS:
        X[c + "_isna"] = df[c].isna().astype(float)
    cats = df[CAT].copy()
    for c in CAT:
        cats[c] = cats[c].where(cats[c].notna(), "missing").astype(str).str.strip()
    dummies = pd.get_dummies(cats, dtype=float)
    return pd.concat([X, dummies], axis=1)


def align(X, feature_names):
    """Make sure columns match the training layout (missing ones become 0)."""
    return X.reindex(columns=feature_names, fill_value=0.0)


def predict_alive(df, model):
    X = align(build_features(df), model["features"])
    X = X.astype(float)
    med = np.array(model["medians"], dtype=float)
    X = X.fillna(pd.Series(med, index=model["features"]))
    mean = np.array(model["means"], dtype=float)
    scale = np.array(model["scales"], dtype=float)
    Z = (X.values - mean) / scale
    z = Z @ np.array(model["coef"], dtype=float) + model["intercept"]
    p_dead = 1.0 / (1.0 + np.exp(-z))
    return np.clip(1.0 - p_dead, 0.0, 1.0)


def main():
    if len(sys.argv) != 3:
        print("Usage: python3 predict.py new_patients.csv out.csv", file=sys.stderr)
        sys.exit(2)
    in_path, out_path = sys.argv[1], sys.argv[2]
    with open(MODEL_FILE) as f:
        model = json.load(f)
    df = pd.read_csv(in_path)
    p = predict_alive(df, model)
    out = pd.DataFrame({"p_alive_6m": np.round(p, 4)})
    out.to_csv(out_path, index=False)
    print(f"Wrote {len(out)} predictions to {out_path}")


if __name__ == "__main__":
    main()
