"""Predict the chance that a very sick hospital patient is alive after 182 days.

Usage:  python3 predict.py new_patients.csv out.csv

Only information known by day 3 is used (day 1 = arrival_date, day 3 = arrival_date + 2 days).
Columns that are only known later (total antibiotic days, average nursing hours, last mobility
score, total bill, ward moves, highest lactate, end-of-stay destination, dates after day 3) are
ignored even if they appear in the input file.

Model files (model.txt, model_params.json) are read from this script's own folder.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

NUMERIC = [
    "age", "long_term_conditions", "home_medicines", "earlier_stay_days",
    "pulse_d1", "pulse_d3", "breaths_d1", "breaths_d3", "upper_pressure_d3",
    "fever_days_d1_d3", "lactate_d3", "egfr_d3", "albumin_d3", "haemoglobin_d3",
    "crp_d3", "troponin_d1", "falls_last_year", "weight_kg", "nutrition_score",
]
CATEGORIES = {
    "arrival": ["emergency", "other hospital", "planned"],
    "main_problem": ["advanced cancer", "heart failure", "kidney failure", "liver failure",
                     "major bleeding", "pneumonia", "sepsis", "stroke"],
    "lives": ["alone", "care home", "with others"],
    "oxygen_d3": ["high flow", "mask", "nasal tube", "none"],
}
DAY3_OFFSET = 2  # day 3 = arrival + 2 days


def _num(df, col):
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index)


def _yes(df, col):
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index)
    s = df[col].astype(str).str.strip().str.lower()
    out = pd.Series(np.nan, index=df.index)
    out[s == "yes"] = 1.0
    out[s == "no"] = 0.0
    return out


def build_features(df):
    """Return a numeric feature matrix (NaN where missing), one row per input row."""
    df = df.reset_index(drop=True)
    X = pd.DataFrame(index=df.index)
    for c in NUMERIC:
        X[c] = _num(df, c)

    sex = df["sex"].astype(str).str.strip().str.upper() if "sex" in df else pd.Series("", index=df.index)
    X["sex_male"] = np.where(sex == "M", 1.0, np.where(sex == "F", 0.0, np.nan))
    X["walks_unaided"] = _yes(df, "walks_unaided")
    X["confused_d3"] = _yes(df, "confused_d3")

    for col, levels in CATEGORIES.items():
        val = df[col].astype(str).str.strip().str.lower() if col in df else pd.Series("", index=df.index)
        for lev in levels:
            X[f"{col}={lev}"] = (val == lev).astype(float)

    # Palliative care and feeding tube count only if they happened by day 3.
    arr = pd.to_datetime(df["arrival_date"], errors="coerce") if "arrival_date" in df else pd.Series(pd.NaT, index=df.index)
    for col in ["palliative_team_date", "feeding_tube_date"]:
        d = pd.to_datetime(df[col], errors="coerce") if col in df else pd.Series(pd.NaT, index=df.index)
        days = (d - arr).dt.days
        X[col.replace("_date", "_by_d3")] = ((days >= 0) & (days <= DAY3_OFFSET)).astype(float)
    return X


def _apply_linear_prep(X, params):
    med = pd.Series(params["median"])
    sd = pd.Series(params["scale"])
    Z = X[params["features"]].fillna(med)
    Z = (Z - pd.Series(params["mean"])) / sd
    return Z.values


def predict_proba(df):
    with open(os.path.join(HERE, "model_params.json")) as f:
        params = json.load(f)
    X = build_features(df)
    if params["type"] == "lightgbm":
        import lightgbm as lgb
        booster = lgb.Booster(model_file=os.path.join(HERE, "model.txt"))
        X = X[params["features"]]
        p = booster.predict(X.values)
    else:
        X = X[params["features"]]
        Z = _apply_linear_prep(X, params)
        coef = np.array(params["coef"])
        p = 1.0 / (1.0 + np.exp(-(Z @ coef + params["intercept"])))
    return np.clip(np.asarray(p, dtype=float), 0.0, 1.0)


def main(argv):
    if len(argv) != 3:
        print("usage: python3 predict.py new_patients.csv out.csv", file=sys.stderr)
        return 2
    inp, outp = argv[1], argv[2]
    df = pd.read_csv(inp, dtype=str, keep_default_na=True)
    # Numeric columns read as text; the feature builder converts them.
    p_dead = predict_proba(df)  # model is trained on "died within 182 days"
    p_alive = 1.0 - p_dead
    pd.DataFrame({"p_alive_6m": np.round(p_alive, 6)}).to_csv(outp, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
