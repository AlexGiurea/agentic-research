#!/usr/bin/env python3
"""Chance of being back in hospital within 30 days.
Usage:  python3 predict.py new_patients.csv out.csv
Each row is scored on its own; nothing is learned from the input file."""
import json, os, re, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

DRUGS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
         "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
         "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide", "examide",
         "citoglipton", "insulin", "glyburide-metformin", "glipizide-metformin",
         "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone"]
COUNTS = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
          "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
IDS = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]
UNKNOWN_ID = {"admission_type_id": 6, "discharge_disposition_id": 18, "admission_source_id": 17}
TEXT = ["race", "gender", "payer_code", "medical_specialty"]
DIAGS = ["diag_1", "diag_2", "diag_3"]
USED = ["age"] + COUNTS + IDS + TEXT + DIAGS + ["max_glu_serum", "A1Cresult"] + DRUGS + ["change", "diabetesMed"]
DIED = {11, 19, 20, 21}
BLANK = {"", "?", "nan", "null", "na", "n/a", "<na>"}
GROUPS = ["missing", "infection", "cancer", "diabetes", "endocrine", "blood", "mental", "nerves",
          "hypertension", "ischaemic", "heartfailure", "rhythm", "otherheart", "stroke", "vessels",
          "pneumonia", "copd", "otherlung", "digestive", "kidney", "otherurinary", "pregnancy",
          "skin", "bones", "symptoms", "injury", "complication", "supplementary", "other"]


def read_csv(path):
    d = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    d.columns = [c.strip() for c in d.columns]
    return d


def text(d, col):
    if col not in d:
        return pd.Series([""] * len(d), index=d.index)
    s = d[col].fillna("").astype(str).str.strip()
    return s.where(~s.str.lower().isin(BLANK), "")


def num(d, col):
    return pd.to_numeric(text(d, col), errors="coerce").replace([np.inf, -np.inf], np.nan)


def age_mid(v):
    m = re.findall(r"\d+(?:\.\d+)?", v)
    if not m:
        return np.nan
    return min(95, (int(float(m[0])) // 10) * 10 + 5)


def norm_code(c):
    c = c.upper()
    if re.fullmatch(r"\d+(\.\d*)?", c):
        whole, _, frac = c.partition(".")
        frac = frac.rstrip("0")
        return str(int(whole)) + ("." + frac if frac else "")
    return c


def group(c):
    if not c:
        return "missing"
    if c[0] == "V":
        return "supplementary"
    if c[0] == "E":
        return "injury"
    try:
        n = int(float(c))
    except ValueError:
        return "other"
    for lo, hi, g in [(1, 139, "infection"), (140, 239, "cancer"), (250, 250, "diabetes"),
                      (240, 279, "endocrine"), (280, 289, "blood"), (290, 319, "mental"),
                      (320, 389, "nerves"), (401, 405, "hypertension"), (410, 414, "ischaemic"),
                      (428, 428, "heartfailure"), (426, 427, "rhythm"), (390, 429, "otherheart"),
                      (430, 438, "stroke"), (440, 459, "vessels"), (480, 488, "pneumonia"),
                      (490, 496, "copd"), (460, 519, "otherlung"), (520, 579, "digestive"),
                      (580, 589, "kidney"), (590, 629, "otherurinary"), (630, 679, "pregnancy"),
                      (680, 709, "skin"), (710, 739, "bones"), (780, 799, "symptoms"),
                      (996, 999, "complication"), (800, 995, "injury")]:
        if lo <= n <= hi:
            return g
    return "other"


def clean(d):
    """Standardised patient table: numbers (NaN = blank) and categories ('' = blank)."""
    o = pd.DataFrame(index=d.index)
    o["age"] = text(d, "age").map(age_mid).astype(float)
    for c in COUNTS:
        o[c] = num(d, c)
    for c in IDS:
        o[c] = num(d, c).fillna(UNKNOWN_ID[c]).astype(int).astype(str)
    for c in TEXT:
        o[c] = text(d, c)
    for c in DIAGS:
        o[c] = text(d, c).map(norm_code)
    for c in ["max_glu_serum", "A1Cresult"]:
        o[c] = text(d, c).replace("", "None")
    for c in DRUGS + ["change", "diabetesMed"]:
        o[c] = text(d, c)
    return o


# columns turned into "average readmission rate seen for this value"
RATE_COLS = IDS + ["gender", "payer_code", "medical_specialty"] + DIAGS + [k + "_group" for k in DIAGS]


def categories(c):
    k = c[[x for x in RATE_COLS if x in c]].copy()
    for x in DIAGS:
        k[x + "_group"] = c[x].map(group)
    return k[RATE_COLS]


def plain_features(c):
    x = c[["age"] + COUNTS].copy()
    x["visits"] = c.number_outpatient + c.number_emergency + c.number_inpatient
    level = {"No": 0, "Down": 1, "Steady": 2, "Up": 3}
    for k in DRUGS:
        x[k] = c[k].map(level).astype(float)
    x["n_drugs"] = sum((c[k].isin(["Down", "Steady", "Up"])).astype(float) for k in DRUGS)
    x["n_changed"] = sum((c[k].isin(["Down", "Up"])).astype(float) for k in DRUGS)
    x["change"] = c.change.map({"No": 0, "Ch": 1}).astype(float)
    x["diabetesMed"] = c.diabetesMed.map({"No": 0, "Yes": 1}).astype(float)
    x["a1c"] = c.A1Cresult.map({"None": 0, "Norm": 1, ">7": 2, ">8": 3}).astype(float)
    x["glucose"] = c.max_glu_serum.map({"None": 0, "Norm": 1, ">200": 2, ">300": 3}).astype(float)
    gs = [c[k].map(group) for k in DIAGS]
    for q in GROUPS[1:]:
        x["any_" + q] = sum((s == q).astype(float) for s in gs)
    for k in DIAGS:
        x[k + "_number"] = pd.to_numeric(c[k], errors="coerce").astype(float)
    return x


def features(c, rates):
    x = plain_features(c)
    k = categories(c)
    for col in RATE_COLS:
        x["rate_" + col] = k[col].map(rates["table"][col]).astype(float).fillna(rates["overall"])
    return x


def died(c):
    return c.discharge_disposition_id.astype(int).isin(DIED).values


def main(src, dst):
    import lightgbm as lgb
    with open(os.path.join(HERE, "model_rates.json")) as f:
        rates = json.load(f)
    d = read_csv(src)
    if len(d):
        c = clean(d)
        x = features(c, rates).values
        p = np.mean([lgb.Booster(model_file=os.path.join(HERE, f)).predict(x, num_threads=1)
                     for f in rates["models"]], axis=0)
        p = np.where(died(c), 0.0, np.clip(p, 0, 1))
    else:
        p = np.array([])
    pd.DataFrame({"p_back_30d": p}).to_csv(dst, index=False)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python3 predict.py new_patients.csv out.csv")
    main(sys.argv[1], sys.argv[2])
