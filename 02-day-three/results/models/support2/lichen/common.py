"""Turns the spreadsheet columns into model inputs (used by train.py and predict.py)."""
import numpy as np
import pandas as pd

# Only things known by about day 3. Left out on purpose: death, d.time, hospdead, sfdm2
# (what happened later), and slos, charges, totcst, totmcst, avtisst (only known afterwards).
NUMERIC = ["age", "num.co", "edu", "scoma", "aps", "hday", "diabetes", "dementia", "meanbp",
           "wblc", "hrt", "resp", "temp", "pafi", "alb", "bili", "crea", "sod", "ph",
           "glucose", "bun", "urine", "adlp", "adls", "adlsc"]
CATEGORIES = {
    "sex": ["female", "male"],
    "dzgroup": ["ARF/MOSF w/Sepsis", "CHF", "COPD", "Cirrhosis", "Colon Cancer", "Coma",
                "Lung Cancer", "MOSF w/Malig"],
    "dzclass": ["ARF/MOSF", "COPD/CHF/Cirrhosis", "Cancer", "Coma"],
    "ca": ["metastatic", "no", "yes"],
    "income": ["under $11k", "$11-$25k", "$25-$50k", ">$50k"],
    "race": ["asian", "black", "hispanic", "other", "white"],
}


def features(d, drop=()):
    def column(name):
        return d[name] if name in d.columns else pd.Series(np.nan, index=d.index)

    X = {c: pd.to_numeric(column(c), errors="coerce") for c in NUMERIC}
    for c, values in CATEGORIES.items():
        text = column(c).astype(object).map(lambda v: v.strip().lower() if isinstance(v, str) else "")
        for v in values:
            X[f"{c}={v}"] = (text == v.lower()).astype(float)
    # "Do not resuscitate" counts only if it was already in place by day 3.
    dnr = column("dnr").astype(object).map(lambda v: v.strip().lower() if isinstance(v, str) else "")
    day = pd.to_numeric(column("dnrday"), errors="coerce")
    X["dnr_by_day3"] = (dnr.str.startswith("dnr") & (day <= 3)).astype(float)
    X = pd.DataFrame(X, index=d.index).astype(float).replace([np.inf, -np.inf], np.nan)
    return X[[c for c in X.columns if c.split("=")[0] not in drop]]
