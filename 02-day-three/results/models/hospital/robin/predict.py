"""Predict the chance that a patient is alive 6 months (182 days) after arrival.

Usage:  python3 predict.py new_patients.csv out.csv

Reads the patient rows (same layout as patients.csv; any cell may be empty)
and writes one column, p_alive_6m, with a number between 0 and 1 per patient.
Uses only the model file saved next to this script (model.joblib).
Each row is scored on its own.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.joblib")

# Only information known at the start of the stay or by day 3 is used.
# Whole-stay results (length of stay, bill, palliative/feeding-tube dates,
# last nurse/ward/antibiotic totals, outcome columns) are deliberately left out,
# because they are not known for a new patient when the chance is needed.
NUM_RAW = ["age", "long_term_conditions", "home_medicines", "earlier_stay_days",
           "pulse_d1", "pulse_d3", "breaths_d1", "breaths_d3", "upper_pressure_d3",
           "fever_days_d1_d3", "egfr_d3", "albumin_d3", "haemoglobin_d3",
           "falls_last_year", "weight_kg", "nutrition_score"]
LOG_RAW = ["lactate_d3", "crp_d3", "troponin_d1"]  # skewed; log-transformed
CAT = ["sex", "arrival", "main_problem", "lives", "walks_unaided",
       "oxygen_d3", "confused_d3"]


def _clean_text(v):
    if isinstance(v, str) and v.strip() != "":
        return v.strip().lower()
    return np.nan


def make_features(df):
    """Build the model's input table from a raw patient table."""
    out = pd.DataFrame(index=df.index)
    for c in NUM_RAW:
        out[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    for c in LOG_RAW:
        v = pd.to_numeric(df[c], errors="coerce") if c in df else pd.Series(np.nan, index=df.index)
        out[c + "_log"] = np.log1p(v.clip(lower=0))
    for c in CAT:
        if c in df:
            out[c] = df[c].map(_clean_text).astype(object)
        else:
            out[c] = np.nan
    return out


def main():
    if len(sys.argv) != 3:
        sys.exit("Usage: python3 predict.py new_patients.csv out.csv")
    import joblib
    model = joblib.load(MODEL_PATH)
    raw = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=True)
    X = make_features(raw)
    p = model.predict_proba(X)[:, 1]
    p = np.clip(p, 0.0, 1.0)
    pd.DataFrame({"p_alive_6m": np.round(p, 4)}).to_csv(sys.argv[2], index=False)


if __name__ == "__main__":
    main()
