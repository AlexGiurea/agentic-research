"""Six-month survival model: chance a patient is alive 182 days after arrival.

Usage:  python3 predict.py new_patients.csv out.csv

Uses only what is known by about day 3 of the stay plus pre-admission details.
Columns recorded during or after the stay (discharge destination, death and
last-contact dates, total cost, ward moves, palliative and feeding-tube
history, last physiotherapy score, peak lactate, total antibiotic days, average
nursing hours) are deliberately ignored, because they would leak the outcome
or are not known for a new patient at the time of prediction.

Each row is scored on its own. Model files are read from this folder.
"""
import os
import sys
import pickle

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.pkl")

NUM_COLS = [
    "age", "long_term_conditions", "home_medicines", "earlier_stay_days",
    "pulse_d1", "pulse_d3", "breaths_d1", "breaths_d3", "upper_pressure_d3",
    "fever_days_d1_d3", "lactate_d3", "egfr_d3", "albumin_d3",
    "haemoglobin_d3", "crp_d3", "troponin_d1", "falls_last_year",
    "weight_kg", "nutrition_score",
]
CAT_COLS = {
    "sex": ["F", "M"],
    "arrival": ["emergency", "other hospital", "planned"],
    "main_problem": ["advanced cancer", "heart failure", "kidney failure",
                     "liver failure", "major bleeding", "pneumonia", "sepsis",
                     "stroke"],
    "lives": ["alone", "care home", "with others"],
    "walks_unaided": ["no", "yes"],
    "oxygen_d3": ["high flow", "mask", "nasal tube", "none"],
    "confused_d3": ["no", "yes"],
}


def build_features(raw):
    """Turn raw rows (same layout as patients.csv) into model features."""
    df = raw.copy()
    X = pd.DataFrame(index=df.index)
    for c in NUM_COLS:
        X[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    X["troponin_d1"] = np.log1p(X["troponin_d1"].clip(lower=0))
    X["crp_d3"] = np.log1p(X["crp_d3"].clip(lower=0))
    X["pulse_change"] = X["pulse_d3"] - X["pulse_d1"]
    X["breaths_change"] = X["breaths_d3"] - X["breaths_d1"]
    for c, levels in CAT_COLS.items():
        v = df[c].astype("string").str.strip().str.lower() if c in df else None
        for lev in levels:
            X[f"{c}={lev}"] = (
                (v == lev).astype(float).where(v.notna(), np.nan)
                if v is not None else np.nan
            )
    X = X.astype(float)
    return X


def load_model():
    with open(MODEL_PATH, "rb") as fh:
        return pickle.load(fh)


def predict_frame(raw, bundle=None):
    """Return one probability per row (chance alive at 182 days)."""
    if bundle is None:
        bundle = load_model()
    X = build_features(raw).reindex(columns=bundle["features"])
    p = bundle["model"].predict_proba(X)[:, 1]
    return np.clip(np.asarray(p, dtype=float), 0.0, 1.0)


def main(argv):
    if len(argv) != 3:
        print("usage: python3 predict.py new_patients.csv out.csv", file=sys.stderr)
        return 2
    raw = pd.read_csv(argv[1], dtype=str, keep_default_na=True)
    if len(raw) == 0:
        pd.DataFrame({"p_alive_6m": []}).to_csv(argv[2], index=False)
        return 0
    p = predict_frame(raw)
    pd.DataFrame({"p_alive_6m": np.round(p, 4)}).to_csv(argv[2], index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
