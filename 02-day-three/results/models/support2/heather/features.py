"""Turns a patients table into the numbers the model reads. Each row is treated on its own."""
import numpy as np
import pandas as pd

NUM = ["age", "num.co", "edu", "scoma", "aps", "hday", "diabetes", "dementia", "dnrday",
       "meanbp", "wblc", "hrt", "resp", "temp", "pafi", "alb", "bili", "crea", "sod", "ph",
       "glucose", "bun", "urine", "adlp", "adls", "adlsc"]
CATS = {
    "sex": ["female", "male"],
    "dzgroup": ["ARF/MOSF w/Sepsis", "CHF", "COPD", "Cirrhosis", "Colon Cancer", "Coma",
                "Lung Cancer", "MOSF w/Malig"],
    "dzclass": ["ARF/MOSF", "COPD/CHF/Cirrhosis", "Cancer", "Coma"],
    "income": ["under $11k", "$11-$25k", "$25-$50k", ">$50k"],
    "race": ["white", "black", "hispanic", "asian", "other"],
    "ca": ["no", "yes", "metastatic"],
    "dnr": ["no dnr", "dnr before sadm", "dnr after sadm"],
}
# death and d.time are what happens to the patient, so they are never used as inputs.
NAMES = NUM + [f"{c}={v}" for c, vals in CATS.items() for v in vals]


def matrix(df):
    """One row per patient, NaN where unknown."""
    n = len(df)
    cols = []
    for c in NUM:
        s = pd.to_numeric(df[c], errors="coerce") if c in df else pd.Series(np.nan, index=df.index)
        cols.append(s.to_numpy(dtype=float))
    for c, vals in CATS.items():
        s = df[c].astype("string").str.strip().str.lower() if c in df else pd.Series(pd.NA, index=df.index, dtype="string")
        known = s.isin([v.lower() for v in vals]).fillna(False).to_numpy(dtype=bool)
        for v in vals:
            hit = (s == v.lower()).fillna(False).to_numpy(dtype=float)
            cols.append(np.where(known, hit, np.nan))
    X = np.column_stack(cols) if n else np.empty((0, len(NAMES)))
    X[~np.isfinite(X)] = np.nan
    return X


def target(df):
    """1 = alive after 182 days."""
    return (~((df["death"] == 1) & (df["d.time"] <= 182))).astype(int).to_numpy()
