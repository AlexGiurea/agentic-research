"""Predict the chance that a diabetic patient is back in hospital within 30 days.

Usage:
    python3 predict.py new_patients.csv out.csv

Input: a CSV in the same layout as patients.csv (any cell may be empty).
Output: out.csv with one column, p_back_30d (0 to 1), one row per input row, same order.

Needs model.txt and levels.json saved next to this file by train.py.
Each row is scored on its own; no other patients are used.
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

NUM_COLS = [
    "weight", "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses",
]
ID_CAT_COLS = [
    "admission_type_id", "discharge_disposition_id", "admission_source_id",
]
CAT_COLS = ["race", "gender", "payer_code", "medical_specialty",
            "max_glu_serum", "A1Cresult"]
DIAG_COLS = ["diag_1", "diag_2", "diag_3"]
DRUG_COLS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "examide", "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone",
    "metformin-rosiglitazone", "metformin-pioglitazone",
]
DRUG_MAP = {"No": 0, "Steady": 1, "Down": 2, "Up": 3}
MISSING = {"", "?", "nan", "NaN", "None", "NULL", "null"}


def _clean(v):
    """Return a stripped string, or None when the cell is empty."""
    if v is None:
        return None
    if isinstance(v, float) and np.isnan(v):
        return None
    s = str(v).strip()
    return None if s in MISSING else s


def _norm_id(v):
    """Normalise an integer code: '3', '3.0' and 3 all become '3'."""
    s = _clean(v)
    if s is None:
        return None
    try:
        f = float(s)
        if f.is_integer():
            return str(int(f))
    except ValueError:
        pass
    return s


def _age(v):
    s = _clean(v)
    if s is None:
        return np.nan
    nums = re.findall(r"\d+(?:\.\d+)?", s)
    if len(nums) >= 2:  # bracket like [50-60)
        return (float(nums[0]) + float(nums[1])) / 2.0
    if len(nums) == 1:
        return float(nums[0])
    return np.nan


def _num(v):
    s = _clean(v)
    if s is None:
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def _diag(v):
    """ICD-9 first three characters as a number. E codes -> 1000+, V codes -> 2000+."""
    s = _clean(v)
    if s is None:
        return np.nan
    if s[0] in "Ee":
        n = _num(s[1:])
        return np.nan if np.isnan(n) else 1000.0 + n
    if s[0] in "Vv":
        n = _num(s[1:])
        return np.nan if np.isnan(n) else 2000.0 + n
    return _num(s)


def _drug(v):
    s = _clean(v)
    return np.nan if s is None else float(DRUG_MAP.get(s, np.nan))


def load_levels():
    with open(os.path.join(HERE, "levels.json")) as f:
        return json.load(f)


def build_features(df, levels):
    """Turn raw rows into a float matrix. Column order is fixed; categorical
    columns are integer codes against the levels seen in training."""
    df = df.copy()
    for c in NUM_COLS + ID_CAT_COLS + CAT_COLS + DIAG_COLS + DRUG_COLS + [
            "age", "change", "diabetesMed"]:
        if c not in df.columns:
            df[c] = None

    cols = {}
    cols["age"] = df["age"].map(_age).astype(float)
    for c in NUM_COLS:
        cols[c] = df[c].map(_num).astype(float)
    for c in ID_CAT_COLS + CAT_COLS:
        vals = df[c].map(_norm_id if c in ID_CAT_COLS else _clean)
        lv = levels[c]
        index = {v: i for i, v in enumerate(lv)}
        cols[c] = vals.map(lambda x: float(index[x]) if x in index else np.nan).astype(float)
    for c in DIAG_COLS:
        cols[c] = df[c].map(_diag).astype(float)
    drug_frame = pd.DataFrame({c: df[c].map(_drug) for c in DRUG_COLS})
    for c in DRUG_COLS:
        cols[c] = drug_frame[c].astype(float)
    cols["n_drugs_prescribed"] = (drug_frame.fillna(0) > 0).sum(axis=1).astype(float)
    cols["n_drugs_changed"] = drug_frame.isin([2, 3]).sum(axis=1).astype(float)
    cols["n_visits_prior"] = (cols["number_outpatient"].fillna(0)
                              + cols["number_emergency"].fillna(0)
                              + cols["number_inpatient"].fillna(0))
    cols["change"] = df["change"].map(lambda v: {"Ch": 1.0, "No": 0.0}.get(_clean(v), np.nan)).astype(float)
    cols["diabetesMed"] = df["diabetesMed"].map(lambda v: {"Yes": 1.0, "No": 0.0}.get(_clean(v), np.nan)).astype(float)
    feature_names = list(cols.keys())
    X = pd.DataFrame(cols, columns=feature_names)
    return X


def categorical_feature_indices(X_columns):
    cat_names = set(ID_CAT_COLS + CAT_COLS)
    return [i for i, c in enumerate(X_columns) if c in cat_names]


def main():
    if len(sys.argv) != 3:
        print("usage: python3 predict.py new_patients.csv out.csv", file=sys.stderr)
        sys.exit(2)
    in_path, out_path = sys.argv[1], sys.argv[2]
    import lightgbm as lgb

    raw = pd.read_csv(in_path, dtype=str, keep_default_na=False, na_values=[])
    levels = load_levels()
    X = build_features(raw, levels)
    booster = lgb.Booster(model_file=os.path.join(HERE, "model.txt"))
    p = booster.predict(X.values, num_threads=1)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    pd.DataFrame({"p_back_30d": p}).to_csv(out_path, index=False)


if __name__ == "__main__":
    main()
