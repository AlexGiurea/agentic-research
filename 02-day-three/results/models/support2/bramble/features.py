"""Turns raw patient rows into model inputs. Each row is handled on its own.
Only things knowable around day 3 of the hospital stay are used. Columns that
record what happened later (death, follow-up days, length of stay, bills,
later decisions) are never read."""
import numpy as np
import pandas as pd

NUMERIC = ["age", "num.co", "edu", "scoma", "aps", "hday", "diabetes", "dementia",
           "meanbp", "wblc", "hrt", "resp", "temp", "pafi", "alb", "bili", "crea",
           "sod", "ph", "glucose", "bun", "urine", "adlp", "adls", "adlsc"]
CATEGORIES = {
    "sex": ["female", "male"],
    "dzgroup": ["ARF/MOSF w/Sepsis", "CHF", "COPD", "Cirrhosis", "Colon Cancer",
                "Coma", "Lung Cancer", "MOSF w/Malig"],
    "ca": ["no", "yes", "metastatic"],
    "income": ["under $11k", "$11-$25k", "$25-$50k", ">$50k"],
    "race": ["white", "black", "hispanic", "asian", "other"],
}

def build(df):
    n = len(df)
    def raw(c):
        return df[c] if c in df.columns else pd.Series([np.nan] * n, index=df.index)
    out = {c: pd.to_numeric(raw(c), errors="coerce").astype(float) for c in NUMERIC}
    for col, levels in CATEGORIES.items():
        s = raw(col).astype(object).map(lambda v: v.strip() if isinstance(v, str) else v)
        for lv in levels:
            out[f"{col}={lv}"] = (s == lv).astype(float)
    # "Do not resuscitate" order, only if already in place by day 3.
    dnr = raw("dnr").astype(object)
    day = pd.to_numeric(raw("dnrday"), errors="coerce")
    known = (dnr == "dnr before sadm") | ((dnr == "dnr after sadm") & (day <= 3))
    out["dnr_by_day3"] = known.astype(float)
    return pd.DataFrame(out, index=df.index)
