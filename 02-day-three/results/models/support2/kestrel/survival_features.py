"""Turns a patient spreadsheet into the numbers the models use. Never uses death or d.time."""
import numpy as np
import pandas as pd

NUM = ["age", "num.co", "edu", "scoma", "aps", "hday", "diabetes", "dementia", "meanbp", "wblc", "hrt",
       "resp", "temp", "pafi", "alb", "bili", "crea", "sod", "ph", "glucose", "bun", "urine", "adlp",
       "adls", "adlsc", "dnrday"]
CATS = {
    "sex": ["female", "male"],
    "dzgroup": ["ARF/MOSF w/Sepsis", "CHF", "COPD", "Cirrhosis", "Colon Cancer", "Coma", "Lung Cancer", "MOSF w/Malig"],
    "dzclass": ["ARF/MOSF", "COPD/CHF/Cirrhosis", "Cancer", "Coma"],
    "ca": ["no", "yes", "metastatic"],
    "dnr": ["no dnr", "dnr after sadm", "dnr before sadm"],
    "race": ["white", "black", "hispanic", "asian", "other"],
    "income": ["under $11k", "$11-$25k", "$25-$50k", ">$50k"],
}
LOG = ["wblc", "bili", "crea", "glucose", "bun", "hday", "pafi", "urine"]
RANGE = {"age": (15, 110), "num.co": (0, 12), "edu": (0, 31), "scoma": (0, 100), "aps": (0, 160), "hday": (1, 200),
         "diabetes": (0, 1), "dementia": (0, 1), "meanbp": (0, 200), "wblc": (0, 200), "hrt": (0, 300), "resp": (0, 90),
         "temp": (30, 43), "pafi": (12, 900), "alb": (0.4, 6.5), "bili": (0, 60), "crea": (0.1, 20), "sod": (105, 185),
         "ph": (6.8, 7.8), "glucose": (0, 1100), "bun": (0, 300), "urine": (0, 9000), "adlp": (0, 7), "adls": (0, 7),
         "adlsc": (0, 7), "dnrday": (-60, 3)}
CLASS_OF = {"ARF/MOSF w/Sepsis": "ARF/MOSF", "MOSF w/Malig": "ARF/MOSF", "CHF": "COPD/CHF/Cirrhosis",
            "COPD": "COPD/CHF/Cirrhosis", "Cirrhosis": "COPD/CHF/Cirrhosis", "Colon Cancer": "Cancer",
            "Lung Cancer": "Cancer", "Coma": "Coma"}


def raw(df):
    """Clean: numbers as numbers (wild values pulled to a sane range), text matched ignoring case/spaces."""
    o = pd.DataFrame(index=range(len(df)))
    for c in NUM:
        s = pd.to_numeric(pd.Series(df[c].to_numpy()), errors="coerce") if c in df else pd.Series(np.nan, index=o.index)
        o[c] = s.replace([np.inf, -np.inf], np.nan).clip(*RANGE[c]).astype(float)
    for c, levels in CATS.items():
        m = {l.lower(): l for l in levels}
        o[c] = pd.Series(df[c].to_numpy()).astype(object).map(
            lambda v: m.get(str(v).strip().lower()) if pd.notna(v) else None) if c in df else None
        o[c] = o[c].astype(object).where(o[c].notna(), None)
    return o


def features(df):
    r = raw(df)
    grp = r["dzgroup"]
    r["dzclass"] = r["dzclass"].where(r["dzclass"].notna(), grp.map(CLASS_OF))
    r["adlsc"] = r["adlsc"].fillna(r["adls"]).fillna(r["adlp"])
    r["dnr"] = r["dnr"].where(r["dnr"].notna() | r["dnrday"].isna() | (r["dnrday"] >= 3),
                              np.where(r["dnrday"] < 0, "dnr before sadm", "dnr after sadm"))
    r["dnrday"] = r["dnrday"].where(r["dnr"].isin(["dnr after sadm", "dnr before sadm"]))
    x = r[NUM].copy()
    for c in LOG:
        x[c] = np.log1p(x[c])
    for c, levels in CATS.items():
        for l in levels:
            x[f"{c}={l}"] = (r[c] == l).astype(float).where(r[c].notna())
    x["dnr_early"] = (r["dnrday"] <= 1).astype(float)
    x["adlp_given"] = r["adlp"].notna().astype(float)
    x["edu_given"] = r["edu"].notna().astype(float)
    x["income_given"] = r["income"].notna().astype(float)
    return x
