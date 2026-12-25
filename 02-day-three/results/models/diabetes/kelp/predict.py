"""Usage: python3 predict.py new_patients.csv out.csv"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NUM = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
       "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
DRUGS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide",
         "glipizide", "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose", "miglitol",
         "troglitazone", "tolazamide", "examide", "citoglipton", "insulin", "glyburide-metformin",
         "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone"]
KEEP_DRUGS = ["metformin", "repaglinide", "glimepiride", "glipizide", "glyburide", "pioglitazone",
              "rosiglitazone", "insulin"]
DIAG = ["diag_1", "diag_2", "diag_3"]
IDS = {"admission_type_id": "6", "discharge_disposition_id": "18", "admission_source_id": "17"}
# What an empty cell is read as. For the id columns this is the file's own "NULL" code.
DEFAULT = {**{d: "No" for d in DRUGS}, **IDS, "max_glu_serum": "None", "A1Cresult": "None",
           "change": "No", "diabetesMed": "Yes"}
CATS = ["race", "gender", "payer_code", "medical_specialty", "max_glu_serum", "A1Cresult", "change",
        "diabetesMed", *IDS]
DEAD = {"11", "19", "20", "21"}
CHAPTERS = [(1, 139, "infect"), (140, 239, "neopl"), (240, 279, "endo"), (280, 289, "blood"),
            (290, 319, "mental"), (320, 389, "nerve"), (390, 459, "circ"), (460, 519, "resp"),
            (520, 579, "digest"), (580, 629, "gu"), (630, 679, "preg"), (680, 709, "skin"),
            (710, 739, "musc"), (740, 759, "congen"), (760, 779, "perinat"), (780, 799, "sympt"),
            (800, 999, "injury")]


def read(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    return df


def _code(s):
    """'1.0' and '01' style numbers become '1'; other text is left alone."""
    n = pd.to_numeric(s, errors="coerce")
    return s.where(n.isna(), n.map(lambda v: "" if pd.isna(v) else f"{v:g}"))


def _chapter(c):
    if not c:
        return "none"
    if c[0] in "Vv":
        return "V"
    if c[0] in "Ee":
        return "E"
    try:
        n = int(float(c))
    except ValueError:
        return "none"
    if n == 250:
        return "diab"
    return next((name for lo, hi, name in CHAPTERS if lo <= n <= hi), "none")


def features(df, medians):
    """Each output row depends only on the same input row (plus fixed medians from training)."""
    def col(c):
        s = df[c] if c in df else pd.Series("", index=df.index)
        s = s.fillna("").astype(str).str.strip()
        return s.where(~s.str.lower().isin(["", "?", "nan", "null", "na"]), "")
    X = {}
    for c in NUM:
        v = pd.to_numeric(col(c), errors="coerce").replace([np.inf, -np.inf], np.nan).clip(lower=0)
        X[c] = v.fillna(medians[c]).astype(float)
    X["age"] = pd.to_numeric(col("age").str.extract(r"(\d+)")[0], errors="coerce").fillna(medians["age"])
    X["has_weight"] = (col("weight") != "").astype(float)
    for c in CATS:
        s = _code(col(c)) if c in IDS else col(c)
        X[c] = s.where(s != "", DEFAULT.get(c, "missing"))
    dr = pd.DataFrame({c: col(c).replace("", "No") for c in DRUGS})
    for c in KEEP_DRUGS:
        X[c] = dr[c]
    X["n_drugs"] = (dr != "No").sum(axis=1).astype(float)
    X["n_up"] = (dr == "Up").sum(axis=1).astype(float)
    X["n_down"] = (dr == "Down").sum(axis=1).astype(float)
    dg = {c: _code(col(c)) for c in DIAG}
    for c in DIAG:
        X[c + "_ch"] = dg[c].map(_chapter)
        X[c] = dg[c].str.split(".").str[0].where(dg[c] != "", "missing")
        X[c + "_full"] = dg[c].where(dg[c] != "", "missing")
    X["prior"] = X["number_outpatient"] + X["number_emergency"] + X["number_inpatient"]
    X["acute_prior"] = X["number_emergency"] + X["number_inpatient"]
    X["meds_per_day"] = X["num_medications"] / X["time_in_hospital"].clip(lower=1)
    X["labs_per_day"] = X["num_lab_procedures"] / X["time_in_hospital"].clip(lower=1)
    return pd.DataFrame(X, index=df.index)


def main(src, dst):
    import joblib
    sys.path.insert(0, HERE)
    from model_def import Ensemble  # noqa: F401  (needed to load the saved model)
    model = joblib.load(os.path.join(HERE, "model.joblib"))
    df = read(src)
    p = model.predict(features(df, model.medians)) if len(df) else np.array([])
    pd.DataFrame({"p_back_30d": np.clip(p, 0, 1)}).to_csv(dst, index=False, float_format="%.6f")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python3 predict.py new_patients.csv out.csv")
    main(sys.argv[1], sys.argv[2])
