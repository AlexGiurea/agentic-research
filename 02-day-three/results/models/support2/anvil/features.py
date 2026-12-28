"""Turns raw rows (patients.csv layout) into model inputs, one row at a time.
Only information known by study day 3 is used."""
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
    "race": ["asian", "black", "hispanic", "other", "white"],
    "ca": ["no", "yes", "metastatic"],
}
CLASS_GROUPS = {"ARF/MOSF": ["ARF/MOSF w/Sepsis", "MOSF w/Malig"], "COPD/CHF/Cirrhosis": ["CHF", "COPD", "Cirrhosis"],
                "Cancer": ["Colon Cancer", "Lung Cancer"], "Coma": ["Coma"]}
INCOME = {"under $11k": 0, "$11-$25k": 1, "$25-$50k": 2, ">$50k": 3}

def make_features(df):
    n = len(df)
    def raw(c):
        return df[c] if c in df.columns else pd.Series([np.nan] * n, index=df.index)
    def num(c):
        return pd.to_numeric(raw(c), errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    def text(c):
        return raw(c).astype(object).where(raw(c).notna(), "").astype(str).str.strip()
    out = {c: num(c) for c in NUMERIC}
    out["adlsc"] = out["adlsc"].fillna(out["adls"]).fillna(out["adlp"])
    group = text("dzgroup").str.lower()
    implied = group.map({g.lower(): k for k, gs in CLASS_GROUPS.items() for g in gs})
    for c, levels in CATEGORIES.items():
        v = text(c).str.lower()
        if c == "dzclass":
            v = v.where(v != "", implied.fillna("").str.lower())
        for lv in levels:
            out[f"{c}={lv}"] = (v == lv.lower()).astype(float)
    out["income"] = text("income").map(INCOME).astype(float)
    # A do-not-resuscitate order counts only if it was written by day 3.
    dnr, day = text("dnr").str.lower(), num("dnrday")
    by3 = day <= 3
    out["dnr_before_admission"] = ((dnr == "dnr before sadm") & ~(day > 3)).astype(float)
    out["dnr_by_day3"] = ((dnr == "dnr after sadm") & by3).astype(float)
    return pd.DataFrame(out, index=df.index)
