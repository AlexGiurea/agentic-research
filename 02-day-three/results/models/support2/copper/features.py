"""Shared feature preparation for training and prediction.

Only columns that are known when a patient is admitted to the study are used.
Outcome-related or post-admission columns are dropped:
death, d.time, hospdead (outcome), slos (days to discharge), charges, totcst,
totmcst, avtisst (cost and treatment totals only known after the stay),
sfdm2 (derived from the 2-month follow-up), dnr and dnrday (DNR status that can
be set after admission).
"""
import numpy as np
import pandas as pd

CATEGORICAL = ["sex", "dzgroup", "dzclass", "income", "race", "ca"]
NUMERIC = [
    "age", "num.co", "edu", "scoma", "aps", "hday", "diabetes", "dementia",
    "meanbp", "wblc", "hrt", "resp", "temp", "pafi", "alb", "bili", "crea",
    "sod", "ph", "glucose", "bun", "urine", "adlp", "adls", "adlsc",
]
ALL_INPUT = CATEGORICAL + NUMERIC

# Values that are clearly impossible are treated as missing.
PLAUSIBLE = {
    "age": (0, 120), "meanbp": (1, 300), "hrt": (1, 300), "resp": (1, 100),
    "temp": (30, 43), "wblc": (0.01, 150), "sod": (100, 190), "ph": (6.5, 8.0),
    "glucose": (1, 2000), "crea": (0.1, 20), "bun": (1, 300), "alb": (0.5, 6),
    "bili": (0.05, 60), "pafi": (20, 1000), "urine": (0, 10000),
}


def label_from_outcome(df):
    """1 = alive at 182 days, 0 = dead within 182 days."""
    dead_early = (df["death"] == 1) & (df["d.time"] <= 182)
    return np.where(dead_early, 0, 1)


def clean(df):
    """Return a copy with only the input columns, types fixed and impossible values removed."""
    out = pd.DataFrame(index=df.index)
    for c in ALL_INPUT:
        if c in df.columns:
            out[c] = df[c]
        else:
            out[c] = np.nan
    for c in NUMERIC:
        out[c] = pd.to_numeric(out[c], errors="coerce")
        if c in PLAUSIBLE:
            lo, hi = PLAUSIBLE[c]
            out.loc[(out[c] < lo) | (out[c] > hi), c] = np.nan
    for c in CATEGORICAL:
        out[c] = out[c].astype("object")
        out[c] = out[c].where(out[c].notna() & (out[c].astype(str).str.strip() != ""), None)
        out[c] = out[c].map(lambda v: None if v is None else str(v).strip().lower())
    return out


def make_matrix(df, medians=None, categories=None):
    """Turn cleaned frame into a numeric matrix. Pass medians/categories when predicting."""
    X = clean(df)
    if medians is None:
        medians = {c: X[c].median() for c in NUMERIC}
        medians = {c: (0.0 if pd.isna(v) else float(v)) for c, v in medians.items()}
        categories = {c: sorted(X[c].dropna().unique().tolist()) for c in CATEGORICAL}
    parts = []
    for c in NUMERIC:
        col = X[c]
        parts.append(col.isna().astype(float).rename(c + "_missing"))
        parts.append(col.fillna(medians[c]).astype(float).rename(c))
    for c in CATEGORICAL:
        col = X[c]
        for level in categories[c]:
            parts.append((col == level).astype(float).rename(f"{c}={level}"))
        parts.append(col.isna().astype(float).rename(c + "_missing"))
    M = pd.concat(parts, axis=1)
    return M.values.astype(float), medians, categories, list(M.columns)
