"""Predict the chance that a diabetic patient is back in hospital within 30 days.

Usage:  python3 predict.py new_patients.csv out.csv

Reads the model files saved in this folder (model.txt and features.json),
treats every row on its own, and writes one column p_back_30d (0 to 1).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

CAT_COLS = [
    "race", "gender", "weight", "admission_type_id", "discharge_disposition_id",
    "admission_source_id", "payer_code", "medical_specialty", "max_glu_serum",
    "A1Cresult", "change", "diabetesMed",
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "examide", "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone",
    "metformin-pioglitazone",
    "diag_chapter_1", "diag_chapter_2", "diag_chapter_3",
]
NUM_COLS = [
    "age_years", "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses",
    "diag_code_1", "diag_code_2", "diag_code_3",
]
DIAG_COLS = ["diag_1", "diag_2", "diag_3"]
FEATURES = CAT_COLS + NUM_COLS

# Plain-English names used in the report.
PLAIN_NAMES = {
    "age_years": "age",
    "number_inpatient": "number of earlier hospital stays (past year)",
    "number_emergency": "number of earlier emergency visits (past year)",
    "number_outpatient": "number of earlier outpatient visits (past year)",
    "number_diagnoses": "number of diagnoses recorded",
    "time_in_hospital": "days in hospital this time",
    "num_medications": "number of different medicines given",
    "num_lab_procedures": "number of lab tests",
    "num_procedures": "number of procedures",
    "diag_code_1": "main diagnosis code",
    "diag_code_2": "second diagnosis code",
    "diag_code_3": "third diagnosis code",
    "diag_chapter_1": "main diagnosis group",
    "diag_chapter_2": "second diagnosis group",
    "diag_chapter_3": "third diagnosis group",
    "discharge_disposition_id": "where the patient was sent on discharge",
    "admission_type_id": "type of admission",
    "admission_source_id": "how the patient was admitted",
    "insulin": "insulin use",
    "A1Cresult": "HbA1c blood test result",
    "max_glu_serum": "glucose blood test result",
    "medical_specialty": "admitting doctor's specialty",
    "payer_code": "insurance type",
    "change": "diabetes medicine changed",
    "diabetesMed": "diabetes medicine prescribed",
    "weight": "weight",
    "race": "race",
    "gender": "sex",
}


def diag_group(code):
    """Map an ICD-9 code string to a broad disease group (as in the source study)."""
    if code is None or code == "" or code != code:
        return "missing"
    s = str(code).strip()
    if s[:1] == "V":
        return "supplementary"
    if s[:1] == "E":
        return "external_injury"
    try:
        v = float(s)
    except ValueError:
        return "other"
    if 390 <= v < 460 or int(v) == 785:
        return "circulatory"
    if 460 <= v < 520 or int(v) == 786:
        return "respiratory"
    if 520 <= v < 580 or int(v) == 787:
        return "digestive"
    if 580 <= v < 630 or int(v) == 788:
        return "genitourinary"
    if 800 <= v < 1000:
        return "injury"
    if 710 <= v < 740:
        return "musculoskeletal"
    if 140 <= v < 240:
        return "neoplasms"
    if int(v) == 250:
        return "diabetes"
    if 240 <= v < 280:
        return "endocrine_other"
    return "other"


def diag_number(code):
    if code is None or code == "" or code != code:
        return np.nan
    s = str(code).strip()
    if s[:1] in ("V", "E"):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def age_midpoint(text):
    """'[70-80)' -> 75. Empty or unknown -> NaN."""
    if not isinstance(text, str) or "-" not in text:
        return np.nan
    try:
        lo, hi = text.strip("[)]( ").split("-")
        return (float(lo) + float(hi)) / 2.0
    except ValueError:
        return np.nan


def load_raw(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    for c in ["admission_type_id", "discharge_disposition_id", "admission_source_id"]:
        if c in df.columns:
            df[c] = df[c].str.replace(r"\.0$", "", regex=True)
    return df


def build_features(df, vocab):
    """Turn raw rows into a numeric matrix. vocab: {col: [known values]} from training.

    Categorical columns become integer codes (unknown or empty -> NaN).
    """
    out = pd.DataFrame(index=df.index)
    out["age_years"] = df["age"].map(age_midpoint) if "age" in df else np.nan
    for c in ["time_in_hospital", "num_lab_procedures", "num_procedures",
              "num_medications", "number_outpatient", "number_emergency",
              "number_inpatient", "number_diagnoses"]:
        out[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    for i, c in enumerate(DIAG_COLS, start=1):
        if c in df:
            out[f"diag_code_{i}"] = df[c].map(diag_number)
            out[f"diag_chapter_{i}"] = df[c].map(diag_group)
        else:
            out[f"diag_code_{i}"] = np.nan
            out[f"diag_chapter_{i}"] = np.nan
    for c in CAT_COLS:
        if c.startswith("diag_chapter_"):
            continue
        out[c] = df[c] if c in df else ""
    for c in CAT_COLS:
        values = vocab.get(c, [])
        lookup = {v: i for i, v in enumerate(values)}
        raw = out[c].astype(str).str.strip()
        out[c] = raw.map(lookup).astype(float)  # unknown or blank -> NaN
    return out[FEATURES].astype(float)


def main():
    if len(sys.argv) != 3:
        print("Usage: python3 predict.py new_patients.csv out.csv")
        sys.exit(1)
    import lightgbm as lgb

    with open(os.path.join(HERE, "features.json"), encoding="utf-8") as f:
        vocab = json.load(f)["vocab"]
    model = lgb.Booster(model_file=os.path.join(HERE, "model.txt"))

    raw = load_raw(sys.argv[1])
    X = build_features(raw, vocab)
    p = model.predict(X.values, num_threads=1)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    pd.DataFrame({"p_back_30d": np.round(p, 6)}).to_csv(sys.argv[2], index=False)


if __name__ == "__main__":
    main()
