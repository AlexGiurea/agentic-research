"""Predict 30-day readmission risk for diabetes hospital stays.

Usage:  python3 predict.py new_patients.csv out.csv
Writes one column, p_back_30d (probability 0-1), one row per input row, same order.
Uses only model.txt and model_meta.json saved next to this file.
"""
import json
import os
import re
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(HERE, "model.txt")
META_FILE = os.path.join(HERE, "model_meta.json")

NUMERIC_COLS = [
    "age_mid", "weight_mid", "time_in_hospital", "num_lab_procedures",
    "num_procedures", "num_medications", "number_outpatient",
    "number_emergency", "number_inpatient", "number_diagnoses",
]
CATEGORICAL_COLS = [
    "race", "gender", "admission_type_id", "discharge_disposition_id",
    "admission_source_id", "payer_code", "medical_specialty",
    "diag_1", "diag_2", "diag_3", "max_glu_serum", "A1Cresult",
    "metformin", "repaglinide", "nateglinide", "chlorpropamide",
    "glimepiride", "acetohexamide", "glipizide", "glyburide", "tolbutamide",
    "pioglitazone", "rosiglitazone", "acarbose", "miglitol", "troglitazone",
    "tolazamide", "examide", "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone",
    "metformin-rosiglitazone", "metformin-pioglitazone", "change", "diabetesMed",
]
MISSING_TOKENS = {"", "?"}
RANGE_RE = re.compile(r"\[\s*(\d+)\s*-\s*(\d+)\s*\)")


def _clean(v):
    """Return a stripped string, or None when the cell is empty / '?'."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip()
    return None if s in MISSING_TOKENS else s


def _norm_code(s):
    """'3' and '3.0' become '3' so ids match however they were written."""
    try:
        f = float(s)
        if f.is_integer():
            return str(int(f))
    except ValueError:
        pass
    return s


def canon_value(col, raw):
    """Canonical string for a categorical cell, or None when missing."""
    s = _clean(raw)
    if s is None:
        return None
    if col.startswith("diag_"):
        # ICD-9 codes: keep the part before the decimal point.
        s = s.split(".")[0]
    return _norm_code(s)


def _range_mid(s):
    s = _clean(s)
    if s is None:
        return np.nan
    m = RANGE_RE.search(s)
    if m:
        return (float(m.group(1)) + float(m.group(2))) / 2.0
    try:
        return float(s)
    except ValueError:
        return np.nan


def _num(s):
    s = _clean(s)
    if s is None:
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def featurize(df, meta):
    """Turn raw rows into the model's numeric matrix. Each row is handled alone."""
    out = pd.DataFrame(index=df.index)
    out["age_mid"] = df["age"].map(_range_mid) if "age" in df else np.nan
    out["weight_mid"] = df["weight"].map(_range_mid) if "weight" in df else np.nan
    for c in NUMERIC_COLS:
        if c in ("age_mid", "weight_mid"):
            continue
        out[c] = df[c].map(_num) if c in df else np.nan
    for c in CATEGORICAL_COLS:
        mapping = meta["categories"][c]
        if c in df:
            vals = df[c].map(lambda v, c=c: canon_value(c, v))
            out[c] = vals.map(lambda s: np.nan if s is None or s not in mapping else mapping[s])
        else:
            out[c] = np.nan
    cols = meta["feature_names"]
    return out[cols].astype(float).to_numpy()


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 predict.py new_patients.csv out.csv")
    in_path, out_path = sys.argv[1], sys.argv[2]
    with open(META_FILE) as f:
        meta = json.load(f)
    booster = lgb.Booster(model_file=MODEL_FILE)
    df = pd.read_csv(in_path, dtype=str, keep_default_na=False)
    X = featurize(df, meta)
    p = booster.predict(X, num_threads=1)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    pd.DataFrame({"p_back_30d": p}).to_csv(out_path, index=False)


if __name__ == "__main__":
    main()
