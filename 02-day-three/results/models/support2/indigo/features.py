"""Turns the raw spreadsheet into model inputs, using only what is known by day 3."""
import numpy as np
import pandas as pd

NUM = ["age", "num.co", "scoma", "aps", "hday", "meanbp", "wblc", "hrt", "resp", "temp",
       "pafi", "alb", "bili", "crea", "sod", "ph", "glucose", "bun", "urine", "adlp", "adls"]
# readings outside these limits are recording errors (e.g. a pulse of 0) and count as "not known"
LIMITS = {"age": (15, 115), "meanbp": (15, 250), "hrt": (15, 320), "resp": (2, 100), "temp": (25, 45),
          "wblc": (0.01, 500), "pafi": (20, 900), "alb": (0.4, 7), "bili": (0.01, 80), "crea": (0.05, 25),
          "sod": (90, 200), "ph": (6.5, 8), "glucose": (5, 2000), "bun": (0.5, 400), "urine": (0, 15000),
          "scoma": (0, 100), "aps": (0, 300), "adlp": (0, 7), "adls": (0, 7), "num.co": (0, 20), "hday": (1, 1000)}
GROUPS = ["ARF/MOSF w/Sepsis", "CHF", "COPD", "Cirrhosis", "Colon Cancer", "Coma", "Lung Cancer", "MOSF w/Malig"]
FAMILY = {"arf/mosf w/sepsis": "arf/mosf", "mosf w/malig": "arf/mosf", "chf": "copd/chf/cirrhosis",
          "copd": "copd/chf/cirrhosis", "cirrhosis": "copd/chf/cirrhosis", "colon cancer": "cancer",
          "lung cancer": "cancer", "coma": "coma"}
LOG = ["hday", "wblc", "pafi", "bili", "crea", "glucose", "bun"]


def _text(df, col):
    if col not in df:
        return pd.Series("", index=df.index)
    return df[col].astype("string").str.strip().str.lower().fillna("")


def build(df):
    X = pd.DataFrame(index=df.index)
    for c in NUM:
        v = pd.to_numeric(df[c], errors="coerce") if c in df else pd.Series(np.nan, index=df.index)
        lo, hi = LIMITS[c]
        X[c] = v.where((v >= lo) & (v <= hi)).astype(float)
    for c in LOG:
        X[c] = np.log(X[c])
    X["urine"] = np.sqrt(X["urine"])
    for c in ["diabetes", "dementia"]:
        X[c] = pd.to_numeric(df[c], errors="coerce").astype(float) if c in df else np.nan
    X["male"] = _text(df, "sex").map({"male": 1.0, "female": 0.0}).astype(float)
    X["ca"] = _text(df, "ca").map({"no": 0.0, "yes": 1.0, "metastatic": 2.0}).astype(float)
    dz = _text(df, "dzgroup")
    for g in GROUPS:
        X["dz_" + g.replace("/", "_").replace(" ", "_")] = (dz == g.lower()).astype(float).where(dz != "")
    # broad illness family, which still helps when the exact group is blank
    cls = _text(df, "dzclass")
    cls = cls.where(cls != "", dz.map(FAMILY).fillna(""))
    for g in ["arf/mosf", "copd/chf/cirrhosis", "cancer", "coma"]:
        X["class_" + g.replace("/", "_")] = (cls == g).astype(float).where(cls != "")
    # do-not-resuscitate order: only counted if it was already written by day 3;
    # an order written later is treated exactly like no order
    dnr = _text(df, "dnr")
    day = pd.to_numeric(df["dnrday"], errors="coerce") if "dnrday" in df else pd.Series(np.nan, index=df.index)
    after = dnr == "dnr after sadm"
    d3 = pd.Series(np.nan, index=df.index)
    d3[dnr == "no dnr"] = 0.0
    d3[after & (day > 3)] = 0.0
    d3[after & (day <= 3)] = 1.0
    d3[dnr == "dnr before sadm"] = 1.0
    X["dnr_by_day3"] = d3
    X["adl"] = X["adls"].fillna(0.4948 + 0.67202 * X["adlp"])
    X["shock"] = X["hrt"] / X["meanbp"]
    X["bun_crea"] = X["bun"] - X["crea"]
    return X
