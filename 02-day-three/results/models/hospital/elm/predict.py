"""Estimate the chance a patient is alive six months (182 days) after arrival.

Usage:  python3 predict.py new_patients.csv out.csv

new_patients.csv uses the same layout as patients.csv (one row per patient;
any cell may be empty). out.csv gets one column, p_alive_6m, one row per
patient in the same order. Each row is scored on its own. The model is a
logistic regression whose parameters are stored in model.json in this folder.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

NUMS = ["age", "long_term_conditions", "home_medicines", "earlier_stay_days", "pulse_d1", "pulse_d3",
        "breaths_d1", "breaths_d3", "upper_pressure_d3", "fever_days_d1_d3", "lactate_d3", "egfr_d3",
        "albumin_d3", "haemoglobin_d3", "crp_d3", "troponin_d1", "falls_last_year", "weight_kg",
        "nutrition_score"]
LOGS = ["lactate_d3", "crp_d3", "troponin_d1"]
CATS = ["sex", "arrival", "main_problem", "lives", "walks_unaided", "oxygen_d3", "confused_d3",
        "palliative_team", "feeding_tube"]


def build_features(d, model):
    """Turn raw rows into the model's columns. Unknown categories score as no category."""
    d = d.copy()
    for c in NUMS + LOGS:
        if c not in d.columns:
            d[c] = np.nan
        d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in CATS:
        if c not in d.columns:
            d[c] = np.nan
    base = {c: d[c] for c in NUMS}
    for c in LOGS:
        base[c + "_log"] = np.log1p(d[c].where(d[c] >= 0))
    base["pulse_chg"] = d["pulse_d3"] - d["pulse_d1"]
    base["breath_chg"] = d["breaths_d3"] - d["breaths_d1"]
    X = pd.DataFrame(base, index=d.index)
    for c in CATS:
        vals = d[c].where(d[c].notna(), "missing").astype(str).str.strip()
        for level in model["cats"][c]:
            X[f"{c}_{level}"] = (vals == level).astype(float)
    # Keep exactly the training columns, in the training order.
    return X.reindex(columns=model["columns"])


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 predict.py new_patients.csv out.csv")
    in_path, out_path = sys.argv[1], sys.argv[2]
    with open(os.path.join(HERE, "model.json")) as f:
        model = json.load(f)

    raw = pd.read_csv(in_path, dtype=str, keep_default_na=True)
    X = build_features(raw, model)

    med = pd.Series(model["median"])[X.columns]
    mu = pd.Series(model["mean"])[X.columns]
    sd = pd.Series(model["scale"])[X.columns]
    Z = (X.fillna(med) - mu) / sd
    z = Z.values @ np.array(model["coef"]) + model["intercept"]
    p = 1.0 / (1.0 + np.exp(-z))
    p = np.clip(p, 0.0, 1.0)

    pd.DataFrame({"p_alive_6m": np.round(p, 6)}).to_csv(out_path, index=False)


if __name__ == "__main__":
    main()
