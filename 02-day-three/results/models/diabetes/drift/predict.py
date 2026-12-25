"""Usage: python3 predict.py new_patients.csv out.csv"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np
import pandas as pd

NUMERIC = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
           "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
# IDs are deliberately not used: they say nothing about a new patient.
NOT_USED = ["encounter_id", "patient_nbr", "readmitted"]
# discharge codes meaning the patient died
DIED = {"11", "19", "20", "21"}


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def clean(df, spec):
    """Row-by-row cleaning: nothing here depends on the other rows."""
    out = {}
    for c in spec["columns"]:
        s = df[c] if c in df.columns else pd.Series("", index=df.index)
        s = s.fillna("").astype(str).str.strip().replace({"?": "", "nan": ""})
        if c in NUMERIC:
            out[c] = pd.to_numeric(s, errors="coerce").fillna(spec["fill"][c]).astype(float)
        else:
            if c.endswith("_id"):
                s = s.str.replace(r"\.0$", "", regex=True)
            out[c] = s.where(s != "", spec["fill"][c])
    x = pd.DataFrame(out, index=df.index)
    x["prior_visits"] = x.number_inpatient + x.number_emergency + x.number_outpatient
    for c in ["diag_1", "diag_2", "diag_3"]:
        x[c + "_group"] = x[c].map(diag_group)
    return x


def diag_group(code):
    if code.startswith("250"):
        return "diabetes"
    if code.startswith(("V", "E")):
        return "other_" + code[0]
    try:
        n = float(code)
    except ValueError:
        return "missing"
    for lo, hi, name in [(390, 460, "heart"), (785, 786, "heart"), (460, 520, "lung"), (786, 787, "lung"),
                         (520, 580, "digestion"), (787, 788, "digestion"), (580, 630, "kidney"),
                         (788, 789, "kidney"), (800, 1000, "injury"), (710, 740, "bones"),
                         (140, 240, "cancer"), (290, 320, "mental"), (680, 710, "skin")]:
        if lo <= n < hi:
            return name
    return "other"


def predict_proba(bundle, df):
    x = clean(df, bundle["spec"])
    p_tree = bundle["lgb"].predict(bundle["tree_enc"].transform(x), num_threads=1)
    p_lin = bundle["logit"].predict_proba(x)[:, 1]
    p = 0.6 * p_tree + 0.4 * p_lin
    p[x.discharge_disposition_id.isin(DIED).to_numpy()] = 0.0
    return np.clip(p, 0, 1)


def main():
    import joblib
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    here = os.path.dirname(os.path.abspath(__file__))
    bundle = joblib.load(os.path.join(here, "model.joblib"))
    df = read(sys.argv[1])
    p = predict_proba(bundle, df) if len(df) else []
    pd.DataFrame({"p_back_30d": p}).to_csv(sys.argv[2], index=False)


if __name__ == "__main__":
    main()
