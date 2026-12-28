"""Chance a very sick hospital patient is still alive 6 months (182 days) after arrival.

Usage:  python3 predict.py new_patients.csv out.csv

Reads the trained model in model.pkl (created by train.py from patients.csv).
Each row is scored on its own. Output has one column, p_alive_6m.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.pkl")

ARRIVALS = ["emergency", "other hospital", "planned"]
PROBLEMS = ["advanced cancer", "heart failure", "kidney failure", "liver failure",
            "major bleeding", "pneumonia", "sepsis", "stroke"]
LIVES = ["alone", "care home", "with others"]
OXYGEN = ["high flow", "mask", "nasal tube", "none"]

NUMERIC = ["age", "long_term_conditions", "home_medicines", "earlier_stay_days",
           "pulse_d1", "pulse_d3", "breaths_d1", "breaths_d3", "upper_pressure_d3",
           "fever_days_d1_d3", "egfr_d3", "albumin_d3", "haemoglobin_d3",
           "falls_last_year", "weight_kg", "nutrition_score", "lactate_d3",
           "crp_d3", "troponin_d1"]
DATES = ["arrival_date", "palliative_team_date", "feeding_tube_date"]


def _text(s):
    return s.astype("string").str.strip().str.lower()


def _eq(s, value):
    """1.0 if the text equals value, else 0.0 (blank counts as not equal)."""
    return s.eq(value).fillna(False).astype(float)


def build_features(raw):
    """Turn raw patient rows (same layout as patients.csv) into model inputs.
    Uses only information available on day 3 of the stay."""
    df = raw.copy()
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in DATES:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    txt = {c: _text(df[c]) for c in ["sex", "arrival", "main_problem", "lives",
                                     "walks_unaided", "oxygen_d3", "confused_d3",
                                     "palliative_team", "feeding_tube"]}

    X = pd.DataFrame(index=df.index)
    for c in ["age", "long_term_conditions", "home_medicines", "earlier_stay_days",
              "pulse_d1", "pulse_d3", "breaths_d1", "breaths_d3", "upper_pressure_d3",
              "fever_days_d1_d3", "egfr_d3", "albumin_d3", "haemoglobin_d3",
              "falls_last_year", "weight_kg", "nutrition_score"]:
        X[c] = df[c]
    X["sex"] = _eq(txt["sex"], "m")
    X["walks_unaided"] = _eq(txt["walks_unaided"], "yes")
    X["confused_d3"] = _eq(txt["confused_d3"], "yes")
    X["palliative_team"] = _eq(txt["palliative_team"], "yes")
    X["feeding_tube"] = _eq(txt["feeding_tube"], "yes")
    X["pal_days"] = (df["palliative_team_date"] - df["arrival_date"]).dt.days.astype(float)
    X["feed_days"] = (df["feeding_tube_date"] - df["arrival_date"]).dt.days.astype(float)
    lact = df["lactate_d3"].where(df["lactate_d3"] > 0)
    crp = df["crp_d3"].where(df["crp_d3"] > 0)
    X["log_lact"] = np.log(lact)
    X["log_crp"] = np.log(crp)
    X["log_trop"] = np.log1p(df["troponin_d1"].clip(lower=0))
    X["pulse_chg"] = df["pulse_d3"] - df["pulse_d1"]
    X["breath_chg"] = df["breaths_d3"] - df["breaths_d1"]
    X["lact_missing"] = df["lactate_d3"].isna().astype(float)
    for v in ARRIVALS:
        X["arrival_" + v] = _eq(txt["arrival"], v)
    for v in PROBLEMS:
        X["main_problem_" + v] = _eq(txt["main_problem"], v)
    for v in LIVES:
        X["lives_" + v] = _eq(txt["lives"], v)
    for v in OXYGEN:
        X["oxygen_d3_" + v] = _eq(txt["oxygen_d3"], v)
    X["lives_missing"] = txt["lives"].isna().astype(float)
    X["home_med_missing"] = df["home_medicines"].isna().astype(float)
    return X


def main(argv):
    if len(argv) != 3:
        print("usage: python3 predict.py new_patients.csv out.csv", file=sys.stderr)
        return 2
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    raw = pd.read_csv(argv[1])
    X = build_features(raw)
    p = model.predict_proba(X)[:, 1]
    p = np.clip(p, 0.0, 1.0)
    pd.DataFrame({"p_alive_6m": np.round(p, 6)}).to_csv(argv[2], index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
