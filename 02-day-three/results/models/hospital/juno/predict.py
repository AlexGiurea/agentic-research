#!/usr/bin/env python3
"""Predict the chance a patient is alive 6 months (182 days) after arrival,
using only information known by day 3.

Usage: python3 predict.py new_patients.csv out.csv
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.json")

# Columns that describe the whole stay or the outcome, or that are not known
# by day 3 (see report.md). They are never used as inputs.
#   left_to, left_date, ward_moves, bill_eur, antibiotic_days, nurse_hours,
#   mobility_score (last entry), lactate_peak (highest over the stay),
#   death_date, last_news_date, palliative_team/feeding_tube (raw flags and
#   dates, replaced by "done by day 3" versions below).

NUM_COLS = [
    "age", "long_term_conditions", "home_medicines", "earlier_stay_days",
    "pulse_d1", "pulse_d3", "breaths_d1", "breaths_d3", "upper_pressure_d3",
    "fever_days_d1_d3", "lactate_d3", "egfr_d3", "albumin_d3",
    "haemoglobin_d3", "crp_d3", "troponin_d1", "falls_last_year",
    "weight_kg", "nutrition_score",
]

CATS = {
    "sex": ["F", "M"],
    "arrival": ["emergency", "other hospital", "planned"],
    "main_problem": ["advanced cancer", "heart failure", "kidney failure",
                     "liver failure", "major bleeding", "pneumonia",
                     "sepsis", "stroke"],
    "lives": ["alone", "care home", "with others"],
    "oxygen_d3": ["high flow", "mask", "nasal tube", "none"],
}


def build_features(df):
    """Turn raw rows (patients.csv layout) into the day-3 feature table.
    Each row is handled on its own; nothing is learned from other rows."""
    df = df.copy()
    out = pd.DataFrame(index=df.index)

    for c in NUM_COLS:
        if c in df.columns:
            out[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            out[c] = np.nan

    for c, levels in CATS.items():
        s = df[c].astype("string").str.strip().str.lower() if c in df.columns else None
        for lv in levels:
            col = f"{c}={lv}"
            if s is None:
                out[col] = np.nan
            else:
                out[col] = np.where(s.isna(), np.nan, (s == lv).astype(float))

    for c in ["walks_unaided", "confused_d3"]:
        if c in df.columns:
            s = df[c].astype("string").str.strip().str.lower()
            out[c] = np.where(s.isna(), np.nan, (s == "yes").astype(float))
        else:
            out[c] = np.nan

    arrival = pd.to_datetime(df["arrival_date"], errors="coerce") if "arrival_date" in df.columns else pd.Series(pd.NaT, index=df.index)
    for flag, date_col, name in [
        ("palliative_team", "palliative_team_date", "palliative_by_d3"),
        ("feeding_tube", "feeding_tube_date", "feeding_by_d3"),
    ]:
        f = df[flag].astype("string").str.strip().str.lower() if flag in df.columns else pd.Series(pd.NA, index=df.index, dtype="string")
        d = pd.to_datetime(df[date_col], errors="coerce") if date_col in df.columns else pd.Series(pd.NaT, index=df.index)
        offset = (d - arrival).dt.days
        done = (f == "yes") & (offset <= 2)  # happened on day 1 to 3
        not_done = (f == "no") | ((f == "yes") & (offset > 2))
        val = pd.Series(np.nan, index=df.index)
        val[done.fillna(False).astype(bool)] = 1.0
        val[not_done.fillna(False).astype(bool)] = 0.0
        out[name] = val

    out["pulse_change_d1_d3"] = out["pulse_d3"] - out["pulse_d1"]
    out["breaths_change_d1_d3"] = out["breaths_d3"] - out["breaths_d1"]
    return out.astype(float)


def load_model():
    import json
    with open(MODEL_PATH) as fh:
        return json.load(fh)


def predict_alive(df, model):
    X = build_features(df)[model["features"]]
    med = pd.Series(model["med"])
    miss = X[model["miss_cols"]].isna().values.astype(float)
    Z = np.hstack([X.fillna(med).values, miss])
    Z = (Z - np.array(model["mu"])) / np.array(model["sd"])
    logit = Z @ np.array(model["coef"]) + model["intercept"]
    p_dead = 1.0 / (1.0 + np.exp(-logit))
    return np.clip(1.0 - p_dead, 0.0, 1.0)


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 predict.py new_patients.csv out.csv")
    new = pd.read_csv(sys.argv[1])
    p_alive = predict_alive(new, load_model())
    pd.DataFrame({"p_alive_6m": p_alive}).to_csv(sys.argv[2], index=False)


if __name__ == "__main__":
    main()
