"""Turns raw rows into model inputs. Every row is processed on its own."""
import numpy as np
import pandas as pd

NUMERIC = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
           "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
DRUGS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide",
         "glipizide", "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
         "miglitol", "troglitazone", "tolazamide", "examide", "citoglipton", "insulin",
         "glyburide-metformin", "glipizide-metformin", "glimepiride-pioglitazone",
         "metformin-rosiglitazone", "metformin-pioglitazone"]
CATS = ["race", "gender", "age", "weight", "admission_type_id", "discharge_disposition_id",
        "admission_source_id", "payer_code", "medical_specialty", "diag_1", "diag_2", "diag_3",
        "max_glu_serum", "A1Cresult", "change", "diabetesMed"] + DRUGS
# encounter_id and patient_nbr are deliberately unused: they are labels, not facts about health.
EXPIRED = {"11", "19", "20", "21"}

def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, skip_blank_lines=False)

def _code(v):
    v = str(v).strip()
    if v in ("", "?", "nan", "NaN"):
        return ""
    try:
        return "%.10g" % float(v)
    except ValueError:
        return v

def _chapter(c):
    if not c:
        return ""
    if c[0] in "VE":
        return c[0]
    try:
        x = float(c)
    except ValueError:
        return ""
    if 250 <= x < 251:
        return "diabetes"
    for hi, name in [(140, "infect"), (240, "neoplasm"), (280, "endocrine"), (290, "blood"),
                     (320, "mental"), (390, "nervous"), (460, "circulatory"), (520, "respiratory"),
                     (580, "digestive"), (630, "genitourinary"), (680, "pregnancy"), (710, "skin"),
                     (740, "musculo"), (780, "congenital"), (800, "symptoms"), (1000, "injury")]:
        if x < hi:
            return name
    return ""

def features(raw):
    """Returns (numeric frame with NaN for blanks, categorical string frame with '' for blanks)."""
    blank = pd.Series("", index=raw.index)
    col = lambda c: raw[c] if c in raw.columns else blank
    num = pd.DataFrame({c: pd.to_numeric(col(c), errors="coerce") for c in NUMERIC}, index=raw.index)
    cat = pd.DataFrame({c: col(c).map(_code) for c in CATS}, index=raw.index)
    for d in ("diag_1", "diag_2", "diag_3"):
        cat[d + "_group"] = cat[d].map(_chapter)
    visits = num[["number_outpatient", "number_emergency", "number_inpatient"]]
    num["visits_total"] = visits.sum(axis=1, min_count=1)
    num["meds_per_day"] = num.num_medications / num.time_in_hospital.clip(lower=1)
    num["labs_per_day"] = num.num_lab_procedures / num.time_in_hospital.clip(lower=1)
    num["drugs_on"] = cat[DRUGS].isin(["Steady", "Up", "Down"]).sum(axis=1)
    num["drugs_changed"] = cat[DRUGS].isin(["Up", "Down"]).sum(axis=1)
    return num, cat

def expired(cat):
    return cat.discharge_disposition_id.isin(EXPIRED).to_numpy()
