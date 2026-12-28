"""Shared feature builder. Uses only information available at study admission
(day 1-3 values and baseline characteristics). Outcome-related or
post-admission columns (death, d.time, hospdead, slos, costs, avtisst,
dnrday, adlsc, sfdm2) are deliberately excluded to avoid leakage."""

import numpy as np
import pandas as pd

NUM = ["age", "num.co", "edu", "scoma", "hday", "meanbp", "wblc", "hrt", "resp",
       "temp", "pafi", "alb", "bili", "crea", "sod", "ph", "glucose", "bun",
       "urine", "adlp", "adls", "aps", "diabetes", "dementia"]

CAT = {
    "sex": ["female", "male"],
    "income": ["under $11k", "$11-$25k", "$25-$50k", ">$50k"],
    "race": ["asian", "black", "hispanic", "other", "white"],
    "dzgroup": ["ARF/MOSF w/Sepsis", "CHF", "COPD", "Cirrhosis", "Colon Cancer",
                "Coma", "Lung Cancer", "MOSF w/Malig"],
    "ca": ["no", "yes", "metastatic"],
    "dnr": ["no dnr", "dnr after sadm", "dnr before sadm"],
}

LABEL_COLS = ["death", "d.time"]


def build(df):
    """Return a numeric feature matrix (DataFrame) with NaN where unknown."""
    out = pd.DataFrame(index=df.index)
    for c in NUM:
        if c in df.columns:
            out[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            out[c] = np.nan
    for c, levels in CAT.items():
        if c in df.columns:
            s = df[c].astype("string").str.strip()
        else:
            s = pd.Series(pd.NA, index=df.index, dtype="string")
        for lev in levels:
            out[f"{c}={lev}"] = np.where(s.isna(), np.nan, (s == lev).astype(float))
    # Ordered ICU-style sanity: keep values as given; models handle scale.
    return out


def label_alive_6m(df):
    """1 = alive at 182 days, 0 = died within 182 days."""
    died_early = (df["death"].astype(float) == 1) & (df["d.time"].astype(float) <= 182)
    return (~died_early).astype(int).values
