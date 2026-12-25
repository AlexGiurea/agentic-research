"""Turns raw patient rows into model inputs, using only what is known by study day 3."""
import numpy as np
import pandas as pd

# Measured or recorded by day 3.
NUMERIC = ["age", "num.co", "edu", "scoma", "aps", "hday", "diabetes", "dementia",
           "meanbp", "wblc", "hrt", "resp", "temp", "pafi", "alb", "bili", "crea",
           "sod", "ph", "glucose", "bun", "urine", "adlp", "adls"]
CATEGORIES = {
    "sex": ["female", "male"],
    "dzgroup": ["ARF/MOSF w/Sepsis", "CHF", "COPD", "Cirrhosis", "Colon Cancer",
                "Coma", "Lung Cancer", "MOSF w/Malig"],
    "dzclass": ["ARF/MOSF", "COPD/CHF/Cirrhosis", "Cancer", "Coma"],
    "ca": ["no", "yes", "metastatic"],
}
# Deliberately never read: death, d.time, hospdead, slos, sfdm2, charges, totcst,
# totmcst, avtisst (all depend on what happens after day 3), race and income, and
# adlsc (a filled-in value whose method is not documented; it added nothing).


def _num(df, col):
    if col not in df:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").astype(float)


def _text(df, col):
    if col not in df:
        return pd.Series("", index=df.index)
    return df[col].fillna("").astype(str).str.strip()


def make_features(df):
    out = {c: _num(df, c) for c in NUMERIC}
    for col, levels in CATEGORIES.items():
        values = _text(df, col).str.lower()
        for level in levels:
            out[f"{col}={level}"] = (values == level.lower()).astype(float)
    # A do-not-resuscitate order counts only if it existed by day 3. The raw dnrday
    # of patients with no order equals their discharge day, so it must not be used.
    dnr = _text(df, "dnr").str.lower()
    out["dnr_by_day3"] = (dnr.str.startswith("dnr") &
                          ((_num(df, "dnrday") <= 3) | (dnr == "dnr before sadm"))).astype(float)
    return pd.DataFrame(out, index=df.index)
