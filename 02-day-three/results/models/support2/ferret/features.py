"""Turns a patient table into model inputs, using only what is known by day 3."""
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
GROUP_CLASS = {"ARF/MOSF w/Sepsis": "ARF/MOSF", "MOSF w/Malig": "ARF/MOSF", "CHF": "COPD/CHF/Cirrhosis",
               "COPD": "COPD/CHF/Cirrhosis", "Cirrhosis": "COPD/CHF/Cirrhosis", "Coma": "Coma",
               "Colon Cancer": "Cancer", "Lung Cancer": "Cancer"}
INCOME = {"under $11k": 0, "$11-$25k": 1, "$25-$50k": 2, ">$50k": 3}
# Deliberately never read: death, d.time, hospdead, slos, charges, totcst, totmcst,
# avtisst (days 3-25), sfdm2 (month 2). They are only known after day 3. Race is left out.


def make_features(df):
    def col(name):
        if name in df.columns:
            return df[name]
        return pd.Series(np.nan, index=df.index, dtype=float)

    out = {}
    for c in NUMERIC:
        out[c] = pd.to_numeric(col(c), errors="coerce").astype(float)
    out["income"] = col("income").map(INCOME).astype(float)
    for c, levels in CATEGORIES.items():
        values = col(c)
        if c == "dzclass":  # follows from the disease group if left empty
            values = values.astype(object).where(values.notna(), col("dzgroup").map(GROUP_CLASS))
        for level in levels:
            out[f"{c}={level}"] = (values == level).astype(float)

    # A do-not-resuscitate order counts only if it existed by day 3.
    dnr = col("dnr")
    day = pd.to_numeric(col("dnrday"), errors="coerce")
    flag = pd.Series(0.0, index=df.index)
    flag[(dnr == "dnr before sadm") | ((dnr == "dnr after sadm") & (day <= 3))] = 1.0
    out["dnr_by_day3"] = flag
    return pd.DataFrame(out, index=df.index)
