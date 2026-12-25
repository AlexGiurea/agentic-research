"""Turns raw patient rows into model inputs. Uses only facts known by about day 3 in hospital."""
import numpy as np
import pandas as pd

NUMERIC = ["age", "num.co", "edu", "scoma", "aps", "hday", "diabetes", "dementia", "meanbp", "wblc",
           "hrt", "resp", "temp", "pafi", "alb", "bili", "crea", "sod", "ph", "glucose", "bun",
           "urine", "adlp", "adls", "adlsc"]
# Fixed category lists, so each row is encoded the same way whatever else is in the file.
CATEGORIES = {
    "sex": ["female", "male"],
    "dzgroup": ["ARF/MOSF w/Sepsis", "CHF", "COPD", "Cirrhosis", "Colon Cancer", "Coma",
                "Lung Cancer", "MOSF w/Malig"],
    "dzclass": ["ARF/MOSF", "COPD/CHF/Cirrhosis", "Cancer", "Coma"],
    "ca": ["no", "yes", "metastatic"],
    "race": ["asian", "black", "hispanic", "other", "white"],
    "income": ["under $11k", "$11-$25k", "$25-$50k", ">$50k"],
}
# Deliberately NOT used (they reveal the outcome or are only known later):
# death, d.time, hospdead, slos, charges, totcst, totmcst, avtisst, sfdm2
# dnr/dnrday are used only as: was a do-not-resuscitate order already in place by day 3?


def make_features(df):
    out = {}
    for c in NUMERIC:
        col = df[c] if c in df else pd.Series(np.nan, index=df.index)
        out[c] = pd.to_numeric(col, errors="coerce").astype(float)
    for c, levels in CATEGORIES.items():
        col = df[c] if c in df else pd.Series(np.nan, index=df.index)
        col = col.astype("string").str.strip()
        for i, level in enumerate(levels):
            flag = (col == level).fillna(False).astype(float)
            out[f"{c}_{i}"] = flag.where(col.notna(), np.nan)
    dnr = df["dnr"].astype("string").str.strip() if "dnr" in df else pd.Series(pd.NA, index=df.index, dtype="string")
    day = pd.to_numeric(df["dnrday"], errors="coerce") if "dnrday" in df else pd.Series(np.nan, index=df.index)
    early = dnr.isin(["dnr before sadm"]).fillna(False) | (dnr.isin(["dnr after sadm"]).fillna(False) & (day <= 3))
    out["dnr_by_day3"] = early.astype(float)
    return pd.DataFrame(out, index=df.index)
