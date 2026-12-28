#!/usr/bin/env python3
"""Predict the chance that a patient is alive 6 months (182 days) after arrival.

Usage:  python3 predict.py new_patients.csv out.csv

Only information known by day 3 of the stay is used (day 1 = arrival day,
so day 3 = arrival date + 2 days). Each patient is scored on their own row.
The model is a logistic regression saved as plain numbers in model.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.json")

NUMERIC = [
    "age", "long_term_conditions", "home_medicines", "earlier_stay_days",
    "pulse_d1", "pulse_d3", "breaths_d1", "breaths_d3", "upper_pressure_d3",
    "fever_days_d1_d3", "lactate_d3", "egfr_d3", "albumin_d3",
    "haemoglobin_d3", "crp_d3", "troponin_d1", "falls_last_year",
    "weight_kg", "nutrition_score",
]
MAIN_PROBLEMS = [
    "advanced cancer", "heart failure", "kidney failure", "liver failure",
    "major bleeding", "pneumonia", "sepsis", "stroke",
]


def _num(d, c):
    return pd.to_numeric(d[c], errors="coerce") if c in d else pd.Series(np.nan, index=d.index)


def _text(d, c):
    if c not in d:
        return pd.Series("", index=d.index)
    return d[c].fillna("").astype(str).str.strip().str.lower()


def build_features(d):
    """Turn raw rows (same layout as patients.csv) into model inputs.
    Only day-3 information is used."""
    d = d.copy()
    X = pd.DataFrame(index=d.index)
    for c in NUMERIC:
        X[c] = _num(d, c)
    sex = _text(d, "sex")
    X["male"] = (sex == "m").astype(float)
    X["walks_unaided"] = (_text(d, "walks_unaided") == "yes").astype(float)
    X["confused_d3"] = (_text(d, "confused_d3") == "yes").astype(float)
    arrival = _text(d, "arrival")
    X["arr_emergency"] = (arrival == "emergency").astype(float)
    X["arr_other"] = (arrival == "other hospital").astype(float)
    mp = _text(d, "main_problem")
    for v in MAIN_PROBLEMS:
        X["mp_" + v] = (mp == v).astype(float)
    lives = _text(d, "lives")
    X["lives_alone"] = (lives == "alone").astype(float)
    X["lives_care"] = (lives == "care home").astype(float)
    X["lives_na"] = (lives == "").astype(float)
    o2 = _text(d, "oxygen_d3")
    X["o2_high flow"] = (o2 == "high flow").astype(float)
    X["o2_mask"] = (o2 == "mask").astype(float)
    X["o2_nasal tube"] = (o2 == "nasal tube").astype(float)
    # Palliative team / feeding tube count only if they happened by day 3.
    arr_date = pd.to_datetime(d["arrival_date"], errors="coerce") if "arrival_date" in d else None
    for flag, date_col, out in [
        ("palliative_team", "palliative_team_date", "pall_d3"),
        ("feeding_tube", "feeding_tube_date", "feed_d3"),
    ]:
        ok = pd.Series(False, index=d.index)
        if arr_date is not None and date_col in d:
            when = pd.to_datetime(d[date_col], errors="coerce")
            gap = (when - arr_date).dt.days
            ok = (gap <= 2).fillna(False)
        X[out] = ok.astype(float)
    return X


def load_model():
    with open(MODEL_PATH) as f:
        return json.load(f)


def predict_alive(df, model=None):
    model = model or load_model()
    X = build_features(df)[model["features"]]
    med = pd.Series(model["median"])
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(med)
    Z = (X.values - np.array(model["mean"])) / np.array(model["scale"])
    logit = Z @ np.array(model["coef"]) + model["intercept"]
    p_dead = 1.0 / (1.0 + np.exp(-logit))
    p_alive = np.clip(1.0 - p_dead, 0.0, 1.0)
    return p_alive


def main():
    if len(sys.argv) != 3:
        print("Usage: python3 predict.py new_patients.csv out.csv", file=sys.stderr)
        sys.exit(1)
    inp, outp = sys.argv[1], sys.argv[2]
    df = pd.read_csv(inp, dtype=str, keep_default_na=True)
    if len(df) == 0:
        pd.DataFrame({"p_alive_6m": []}).to_csv(outp, index=False)
        return
    p = predict_alive(df)
    pd.DataFrame({"p_alive_6m": np.round(p, 4)}).to_csv(outp, index=False)


if __name__ == "__main__":
    main()
