"""Turns a table shaped like patients.csv into model inputs.
Only uses things known by day 3 of the study, so nothing that reveals the outcome."""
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
}
NAMES = NUMERIC + [f"{c}={v}" for c, vs in CATEGORIES.items() for v in vs] + ["dnr_by_day3"]


def make_features(df):
    def col(name):
        return df[name] if name in df.columns else pd.Series(np.nan, index=df.index)

    out = {c: pd.to_numeric(col(c), errors="coerce") for c in NUMERIC}
    for c, values in CATEGORIES.items():
        text = col(c).astype("string").str.strip().str.lower()
        for v in values:
            flag = (text == v.lower()).fillna(False).astype(float)
            out[f"{c}={v}"] = flag.where(text.notna(), np.nan)
    # A do-not-resuscitate order counts only if it existed by day 3. Later orders
    # (and dnrday for "no dnr", which is the discharge day) would give away the future.
    dnr = col("dnr").astype("string").str.strip().str.lower()
    day = pd.to_numeric(col("dnrday"), errors="coerce")
    by3 = (dnr == "dnr before sadm").fillna(False) | (
        (dnr == "dnr after sadm").fillna(False) & (day <= 3))
    out["dnr_by_day3"] = by3.astype(float).where(dnr.notna(), np.nan)
    return pd.DataFrame(out, index=df.index)[NAMES].astype(float)
