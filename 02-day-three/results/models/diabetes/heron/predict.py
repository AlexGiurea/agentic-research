"""Predict the chance that a diabetic patient is back in hospital within 30 days.

Usage:  python3 predict.py new_patients.csv out.csv

Input : CSV in the same layout as patients.csv (one row per hospital stay).
        Any cell may be empty. Columns 'readmitted', 'encounter_id' and
        'patient_nbr' are ignored if present.
Output: CSV with one column, p_back_30d (a number between 0 and 1), one row
        per input row, in the same order.

The trained model is stored in model.pkl in this folder (made by build_model.py).
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")

import pickle
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.pkl")

# ICD-9 chapters (first three digits) used to group the three diagnosis codes.
ICD_CHAPTERS = [
    (1, 139, "infectious"), (140, 239, "neoplasm"), (240, 279, "endocrine_metabolic"),
    (280, 289, "blood"), (290, 319, "mental"), (320, 389, "nervous"),
    (390, 459, "circulatory"), (460, 519, "respiratory"), (520, 579, "digestive"),
    (580, 629, "genitourinary"), (630, 679, "pregnancy"), (680, 709, "skin"),
    (710, 739, "musculoskeletal"), (740, 759, "congenital"), (760, 779, "perinatal"),
    (780, 799, "symptoms"), (800, 999, "injury_poisoning"),
]

DRUGS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide", "examide",
    "citoglipton", "insulin", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
]
DRUG_CODE = {"No": 0, "Steady": 1, "Up": 2, "Down": 3}

CODED_CATS = [
    "admission_type_id", "discharge_disposition_id", "admission_source_id",
    "payer_code", "medical_specialty", "race", "gender",
    "max_glu_serum", "A1Cresult", "diag_1_chap", "diag_2_chap", "diag_3_chap",
]
NUMERIC_COLS = [
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
]
MISSING_TOKENS = {"", "?", "nan", "NaN", "NA", "null", "NULL"}


def _text(raw, name):
    """Column as stripped strings; empty / '?' cells become NaN."""
    if name not in raw.columns:
        return pd.Series(np.nan, index=raw.index, dtype=object)
    s = raw[name].astype(str).str.strip()
    return s.where(~s.isin(MISSING_TOKENS), np.nan)


def _int_text(raw, name):
    """Integer-coded column as text such as '6' (so it works as a category)."""
    n = pd.to_numeric(_text(raw, name), errors="coerce")
    return n.map(lambda x: str(int(x)) if pd.notna(x) else np.nan)


def _age_mid(s):
    def f(v):
        if not isinstance(v, str):
            return np.nan
        m = re.match(r"\[(\d+)-(\d+)\)", v)
        return (int(m.group(1)) + int(m.group(2))) / 2 if m else np.nan
    return s.map(f)


def _weight_num(s):
    def f(v):
        if not isinstance(v, str):
            return np.nan
        m = re.match(r"\[(\d+)-(\d+)\)", v)
        if m:
            return (int(m.group(1)) + int(m.group(2))) / 2
        m = re.match(r">\s*(\d+)", v)
        if m:
            return float(m.group(1))
        return pd.to_numeric(v, errors="coerce")
    return s.map(f)


def _icd(s):
    """Return (numeric code, chapter name) for an ICD-9 text code."""
    def num(v):
        if not isinstance(v, str) or v[:1] in ("V", "E"):
            return np.nan
        return pd.to_numeric(v, errors="coerce")

    def chap(v):
        if not isinstance(v, str):
            return "missing"
        if v[:1] == "V":
            return "V_codes"
        if v[:1] == "E":
            return "E_codes"
        x = pd.to_numeric(v, errors="coerce")
        if pd.isna(x):
            return "other"
        for lo, hi, name in ICD_CHAPTERS:
            if lo <= x <= hi:
                return name
        return "other"

    return s.map(num), s.map(chap)


def build_features(raw, enc):
    """Turn raw patient rows into the model's feature table.

    `enc` holds the category levels learned at training time, so new data is
    encoded the same way. Each row is handled on its own."""
    raw = raw.copy()
    out = pd.DataFrame(index=raw.index)

    out["age"] = _age_mid(_text(raw, "age"))
    out["weight"] = _weight_num(_text(raw, "weight"))
    for c in NUMERIC_COLS:
        out[c] = pd.to_numeric(_text(raw, c), errors="coerce")
    out["prior_visits_total"] = out["number_outpatient"] + out["number_emergency"] + out["number_inpatient"]

    out["admission_type_id"] = _int_text(raw, "admission_type_id")
    out["discharge_disposition_id"] = _int_text(raw, "discharge_disposition_id")
    out["admission_source_id"] = _int_text(raw, "admission_source_id")
    out["payer_code"] = _text(raw, "payer_code")
    out["medical_specialty"] = _text(raw, "medical_specialty")
    out["race"] = _text(raw, "race")
    out["gender"] = _text(raw, "gender")
    out["max_glu_serum"] = _text(raw, "max_glu_serum")
    out["A1Cresult"] = _text(raw, "A1Cresult")

    for k in (1, 2, 3):
        num, chap = _icd(_text(raw, f"diag_{k}"))
        out[f"diag_{k}_num"] = num
        out[f"diag_{k}_chap"] = chap
        out[f"diag_{k}_is_diabetes"] = ((num >= 250) & (num < 251)).astype(float).where(num.notna())

    drug_codes = pd.DataFrame(index=raw.index)
    for d in DRUGS:
        code = _text(raw, d).map(DRUG_CODE)
        out[f"drug_{d}"] = code
        drug_codes[d] = code
    out["n_drugs_taken"] = (drug_codes > 0).sum(axis=1).where(drug_codes.notna().any(axis=1))
    out["n_drugs_changed"] = drug_codes.isin([2, 3]).sum(axis=1).where(drug_codes.notna().any(axis=1))

    out["med_change"] = _text(raw, "change").map({"Ch": 1, "No": 0})
    out["diabetes_med_yes"] = _text(raw, "diabetesMed").map({"Yes": 1, "No": 0})

    # Categorical columns: keep only the levels seen in training; others become missing.
    for c in CODED_CATS:
        col = out[c].astype(object)
        if enc.get("levels") is None or c not in enc["levels"]:  # training run, levels not yet known
            out[c] = col
            continue
        if c == "medical_specialty":
            col = col.where(col.isin(enc["levels"][c]) | col.isna(), "other")
        col = col.where(col.isin(enc["levels"][c]) | col.isna(), np.nan)
        out[c] = pd.Categorical(col, categories=enc["levels"][c])

    if enc.get("features") is None:  # training run: keep every column
        return out
    return out[enc["features"]]


def load_model():
    with open(MODEL_PATH, "rb") as fh:
        return pickle.load(fh)


def predict_frame(raw, bundle=None):
    if bundle is None:
        bundle = load_model()
    X = build_features(raw, bundle["enc"])
    p = bundle["model"].predict_proba(X)[:, 1]
    return np.clip(p, 0.0, 1.0)


def main(argv):
    if len(argv) != 3:
        print("usage: python3 predict.py new_patients.csv out.csv", file=sys.stderr)
        return 2
    raw = pd.read_csv(argv[1], dtype=str, keep_default_na=False)
    if len(raw) == 0:
        pd.DataFrame({"p_back_30d": []}).to_csv(argv[2], index=False)
        return 0
    p = predict_frame(raw)
    pd.DataFrame({"p_back_30d": np.round(p, 6)}).to_csv(argv[2], index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
