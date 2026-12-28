"""Turns the raw spreadsheet columns into the numbers the models use.
The outcome columns (death, d.time) are never read here."""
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
    "race": ["asian", "black", "hispanic", "other", "white"],
    "ca": ["no", "yes", "metastatic"],
    "dnr": ["no dnr", "dnr after sadm", "dnr before sadm"],
}
INCOME = {"under $11k": 0, "$11-$25k": 1, "$25-$50k": 2, ">$50k": 3}


def make_features(df):
    def column(name):
        return df[name] if name in df.columns else pd.Series(np.nan, index=df.index)

    out = {c: pd.to_numeric(column(c), errors="coerce").astype(float) for c in NUM}
    out["income"] = column("income").map(INCOME).astype(float)
    for name, levels in CATS.items():
        values = column(name).astype(object)
        known = values.isin(levels)
        for level in levels:
            out[f"{name}={level}"] = (values == level).astype(float).where(known, np.nan)
    return pd.DataFrame(out, index=df.index)
