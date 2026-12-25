#!/usr/bin/env python3
"""Predict the chance that a diabetes patient is back in hospital within 30 days.

Usage:  python3 predict.py new_patients.csv out.csv

Input : CSV in the same layout as patients.csv (any cell may be empty).
Output: CSV with one column, p_back_30d (0 to 1), one row per input row, same order.

Each row is scored on its own: no statistics are computed across patients.
The model is loaded from files saved next to this script (model.txt, vocab.json).
"""
import json
import os
import re
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

DRUG_COLS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "examide", "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone",
    "metformin-pioglitazone",
]
DRUG_MAP = {"no": 0, "steady": 1, "down": 2, "up": 3}
GLU_MAP = {"none": 0, "norm": 1, ">200": 2, ">300": 3}
A1C_MAP = {"none": 0, "norm": 1, ">7": 2, ">8": 3}
CATEGORICAL_VOCAB_COLS = ["race", "gender", "payer_code", "medical_specialty"]
DIAG_COLS = ["diag_1", "diag_2", "diag_3"]
ID_COLS = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]
NUM_COLS = [
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
]


def _icd9_number(code):
    """ICD-9 code (first three characters) -> number. V and E codes are shifted."""
    code = str(code).strip()
    if not code:
        return np.nan
    if code[0] in "Vv":
        m = re.match(r"\d+", code[1:])
        return 2000.0 + float(m.group()) if m else np.nan
    if code[0] in "Ee":
        m = re.match(r"\d+", code[1:])
        return 3000.0 + float(m.group()) if m else np.nan
    m = re.match(r"\d+", code)
    return float(m.group()) if m else np.nan


def _icd9_chapter(num):
    """Map the numeric ICD-9 value to a broad disease chapter code (0 to 17)."""
    if np.isnan(num):
        return np.nan
    if num >= 3000:
        return 17.0  # external causes
    if num >= 2000:
        return 16.0  # supplementary V codes
    bounds = [139, 239, 279, 289, 319, 389, 459, 519, 579, 629, 679, 709,
              739, 759, 779, 799, 999]
    for i, b in enumerate(bounds):
        if num <= b:
            return float(i)
    return 16.0


def _age_midpoint(s):
    m = s.astype(str).str.extract(r"\[(\d+)-(\d+)\)")
    return (m[0].astype(float) + m[1].astype(float)) / 2.0


def _weight_midpoint(s):
    s = s.astype(str).str.strip()
    out = pd.Series(np.nan, index=s.index)
    m = s.str.extract(r"\[(\d+)-(\d+)\)")
    ok = m[0].notna()
    out[ok] = (m.loc[ok, 0].astype(float) + m.loc[ok, 1].astype(float)) / 2.0
    gt = s.str.match(r"^>\s*\d+")
    out[gt] = s[gt].str.extract(r"(\d+)")[0].astype(float)
    return out


def build_features(df, vocab):
    """Turn raw rows (strings, as in patients.csv) into the model's numeric features.

    Only the row itself is used. Unknown categories become missing values.
    """
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    for c in df.columns:
        df[c] = df[c].fillna("").astype(str).str.strip()
    X = pd.DataFrame(index=df.index)

    for c in NUM_COLS + ID_COLS:
        X[c] = pd.to_numeric(df[c].replace("", np.nan), errors="coerce")

    X["age"] = _age_midpoint(df["age"])
    X["weight"] = _weight_midpoint(df["weight"])

    for c in CATEGORICAL_VOCAB_COLS:
        mapping = vocab["categories"][c]
        X[c] = df[c].map(lambda v, m=mapping: m.get(v, np.nan)).astype(float)

    for c in DIAG_COLS:
        nums = df[c].map(_icd9_number)
        X[c] = nums
        X[c + "_chapter"] = nums.map(_icd9_chapter)
    X["diag_is_diabetes"] = ((X["diag_1"] >= 250) & (X["diag_1"] < 251)).astype(float)

    drug_vals = pd.DataFrame(index=df.index)
    for c in DRUG_COLS:
        drug_vals[c] = df[c].str.lower().map(DRUG_MAP)
    X["n_drugs_prescribed"] = (drug_vals.fillna(0) > 0).sum(axis=1)
    X["n_drugs_changed"] = drug_vals.isin([2, 3]).sum(axis=1)
    X["insulin_status"] = drug_vals["insulin"]
    X["metformin_status"] = drug_vals["metformin"]

    X["max_glu_serum"] = df["max_glu_serum"].str.lower().map(
        {k.lower(): v for k, v in GLU_MAP.items()})
    X["A1Cresult"] = df["A1Cresult"].str.lower().map(
        {k.lower(): v for k, v in A1C_MAP.items()})
    X["change"] = df["change"].str.lower().map({"ch": 1, "change": 1, "no": 0})
    X["diabetesMed"] = df["diabetesMed"].str.lower().map({"yes": 1, "no": 0})

    X["n_prior_visits"] = X["number_outpatient"] + X["number_emergency"] + X["number_inpatient"]
    X["lab_per_day"] = X["num_lab_procedures"] / X["time_in_hospital"].replace(0, np.nan)
    X["meds_per_day"] = X["num_medications"] / X["time_in_hospital"].replace(0, np.nan)
    return X


def load_bundle():
    import lightgbm as lgb
    with open(os.path.join(HERE, "vocab.json")) as f:
        vocab = json.load(f)
    booster = lgb.Booster(model_file=os.path.join(HERE, "model.txt"))
    return booster, vocab


def predict_frame(df):
    booster, vocab = load_bundle()
    X = build_features(df, vocab)
    X = X[vocab["feature_order"]]
    p = booster.predict(X, num_threads=1)
    return np.clip(np.asarray(p, dtype=float), 0.0, 1.0)


def main(argv):
    if len(argv) != 3:
        print("usage: python3 predict.py new_patients.csv out.csv", file=sys.stderr)
        return 2
    src, dst = argv[1], argv[2]
    df = pd.read_csv(src, dtype=str, keep_default_na=False)
    p = predict_frame(df)
    pd.DataFrame({"p_back_30d": p}).to_csv(dst, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
