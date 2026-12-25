"""Turns raw spreadsheet rows into model inputs. Uses only what is known by day 3.
Every row is handled on its own (no statistics computed across new patients)."""
import numpy as np
import pandas as pd

NUMERIC = ["age", "num.co", "edu", "scoma", "aps", "hday", "diabetes", "dementia",
           "meanbp", "wblc", "hrt", "resp", "temp", "pafi", "alb", "bili", "crea",
           "sod", "ph", "glucose", "bun", "urine", "adlp", "adls", "adlsc"]
CATEGORIES = {
    "sex": ["female", "male"],
    "dzgroup": ["ARF/MOSF w/Sepsis", "CHF", "COPD", "Cirrhosis", "Colon Cancer",
                "Coma", "Lung Cancer", "MOSF w/Malig"],
    "dzclass": ["ARF/MOSF", "COPD/CHF/Cirrhosis", "Cancer", "Coma"],
    "ca": ["no", "yes", "metastatic"],
}
# Deliberately NOT used (only known after day 3, or are the outcome itself):
# death, d.time, hospdead, slos, charges, totcst, totmcst, avtisst, sfdm2,
# and any "do not resuscitate" order written after day 3.
# Also not used: race, income.
DNR_LAST_DAY = 2  # days after study entry; entry is day 1, so 2 = day 3


def make_features(df):
    out = {}
    for c in NUMERIC:
        v = df[c] if c in df else pd.Series(np.nan, index=df.index)
        out[c] = pd.to_numeric(v, errors="coerce").astype(float)
    for c, levels in CATEGORIES.items():
        v = df[c].astype("string").str.strip() if c in df else pd.Series(pd.NA, index=df.index, dtype="string")
        for level in levels:
            out[f"{c}={level}"] = (v == level).fillna(False).astype(float)
    dnr = df["dnr"].astype("string").str.strip() if "dnr" in df else pd.Series(pd.NA, index=df.index, dtype="string")
    day = pd.to_numeric(df["dnrday"], errors="coerce") if "dnrday" in df else pd.Series(np.nan, index=df.index)
    before = (dnr == "dnr before sadm").fillna(False)
    early = (dnr == "dnr after sadm").fillna(False) & (day <= DNR_LAST_DAY)
    out["dnr_before_study"] = before.astype(float)
    out["dnr_by_day3"] = (before | early).astype(float)
    return pd.DataFrame(out, index=df.index)
