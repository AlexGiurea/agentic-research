"""Turns a spreadsheet of hospital stays into the numbers the model reads. Used for training and prediction."""
import numpy as np
import pandas as pd

DIED = {"11", "19", "20", "21"}
MISSING = {"", "?", "none", "nan", "null", "na"}
NUMERIC = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
           "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
MEDS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "glipizide", "glyburide",
        "pioglitazone", "rosiglitazone", "acarbose", "insulin", "glyburide-metformin"]
PLAIN = ["race", "gender", "weight", "admission_type_id", "discharge_disposition_id", "admission_source_id",
         "payer_code", "medical_specialty", "max_glu_serum", "A1Cresult", "change", "diabetesMed"] + MEDS
DIAG = ["diag_1", "diag_2", "diag_3"]
CATEGORICAL = PLAIN + DIAG + [d + "_group" for d in DIAG]


def clean(v):
    """One cell as text; '' means unknown. 8, 8.0 and 008 all read the same."""
    s = str(v).strip()
    if s.lower() in MISSING:
        return ""
    try:
        f = float(s)
    except ValueError:
        return s
    if not np.isfinite(f):
        return ""
    return str(int(f)) if f == int(f) else repr(f)


def icd_group(code):
    if not code:
        return ""
    if code[0] in "VE":
        return code[0]
    try:
        x = float(code)
    except ValueError:
        return "other"
    n = int(x)
    if n == 250:
        return "diabetes"
    if 390 <= n <= 459 or n == 785:
        return "circulatory"
    if 460 <= n <= 519 or n == 786:
        return "respiratory"
    if 520 <= n <= 579 or n == 787:
        return "digestive"
    if 580 <= n <= 629 or n == 788:
        return "genitourinary"
    if 800 <= n <= 999:
        return "injury"
    if 710 <= n <= 739:
        return "musculoskeletal"
    if 140 <= n <= 239:
        return "neoplasm"
    if 290 <= n <= 319:
        return "mental"
    return "other"


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def table(df):
    """Cleaned columns: numbers (NaN if unknown) and text categories."""
    n = len(df)
    col = lambda c: [clean(v) for v in df[c]] if c in df else [""] * n
    out = {}
    for c in NUMERIC:
        out[c] = pd.to_numeric(pd.Series(col(c), dtype=object), errors="coerce").to_numpy(float)
    ages = []
    for v in col("age"):
        t = v.strip("[]() ").split("-")[0]
        try:
            ages.append(float(int(float(t) // 10 * 10) + 5))
        except (ValueError, OverflowError):
            ages.append(np.nan)
    out["age"] = np.array(ages)
    for c in PLAIN:
        out[c] = col(c)
    for c in DIAG:
        out[c] = col(c)
        out[c + "_group"] = [icd_group(v) for v in out[c]]
    return pd.DataFrame(out)


def fit_encoding(t):
    """Medians for unknown numbers, and the list of known values for each category (rare ones pooled)."""
    med = {c: float(np.nanmedian(t[c])) for c in NUMERIC + ["age"]}
    vocab = {}
    for c in CATEGORICAL:
        counts = t[c].value_counts()
        vocab[c] = sorted(k for k, v in counts.items() if k and v >= 30)
    return {"median": med, "vocab": vocab}


def encode(t, enc):
    """Matrix of numbers. Category codes: 0 unknown, 1 rare/unseen, 2+ known values."""
    cols = []
    for c in NUMERIC + ["age"]:
        x = t[c].to_numpy(float)
        cols.append(np.where(np.isfinite(x), x, enc["median"][c]))
    prior = cols[NUMERIC.index("number_inpatient")] + cols[NUMERIC.index("number_emergency")] + cols[NUMERIC.index("number_outpatient")]
    cols.append(prior)
    for c in CATEGORICAL:
        idx = {v: i + 2 for i, v in enumerate(enc["vocab"][c])}
        cols.append(np.array([0 if v == "" else idx.get(v, 1) for v in t[c]], float))
    return np.column_stack(cols)


FEATURES = NUMERIC + ["age", "prior_visits"] + CATEGORICAL
N_NUM = len(NUMERIC) + 2


def linear_matrix(X, enc):
    """Inputs for the linear part: scaled counts (plain and log) and one column per category value."""
    from scipy import sparse
    num = np.maximum(X[:, :N_NUM], 0)
    blocks = [sparse.csr_matrix(np.hstack([num / enc["scale"], np.log1p(num)]))]
    for j, c in enumerate(CATEGORICAL):
        k = len(enc["vocab"][c]) + 2
        codes = X[:, N_NUM + j].astype(int)
        blocks.append(sparse.csr_matrix((np.ones(len(X)), (np.arange(len(X)), codes)), shape=(len(X), k)))
    return sparse.hstack(blocks).tocsr()
