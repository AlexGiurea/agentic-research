"""Turns the raw spreadsheet into model inputs, one patient at a time.

Only things knowable by day 3 of the hospital stay are used. Deliberately ignored:
death, hospdead, d.time, slos, sfdm2 (the outcome, or recorded after it),
charges, totcst, totmcst, avtisst (add up over the whole stay), DNR orders made after day 3,
and race / income / education (they did not improve the predictions).
"""
import numpy as np
import pandas as pd

NUM = ["age", "num.co", "scoma", "aps", "hday", "diabetes", "dementia", "meanbp", "wblc",
       "hrt", "resp", "temp", "pafi", "alb", "bili", "crea", "sod", "ph", "glucose", "bun", "urine",
       "adlp", "adls"]
GROUPS = ["ARF/MOSF w/Sepsis", "CHF", "COPD", "Cirrhosis", "Colon Cancer", "Coma", "Lung Cancer",
          "MOSF w/Malig"]
# Values outside these limits are treated as typing errors (i.e. as blank).
LIMITS = {"age": (0, 120), "num.co": (0, 30), "scoma": (0, 100), "aps": (0, 250),
          "hday": (0, 1000), "meanbp": (1, 250), "wblc": (0, 500), "hrt": (1, 350), "resp": (1, 120),
          "temp": (25, 45), "pafi": (10, 1000), "alb": (0.3, 10), "bili": (0, 100), "crea": (0, 40),
          "sod": (90, 200), "ph": (6.3, 8), "glucose": (1, 2000), "bun": (0, 400), "urine": (0, 20000),
          "adlp": (0, 7), "adls": (0, 7)}


def _text(d, c):
    if c not in d:
        return pd.Series("", index=d.index)
    return d[c].astype("object").where(d[c].notna(), "").astype(str).str.strip().str.lower()


def _num(d, c):
    if c not in d:
        return pd.Series(np.nan, index=d.index)
    return pd.to_numeric(d[c], errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)


def make_features(d):
    X = pd.DataFrame(index=d.index)
    for c in NUM:
        v = _num(d, c)
        if c in LIMITS:
            v = v.where(v.between(*LIMITS[c]))
        X[c] = v
    X["adl"] = X["adls"].fillna(X["adlp"])
    sex = _text(d, "sex")
    X["male"] = np.where(sex == "male", 1.0, np.where(sex == "female", 0.0, np.nan))
    g = _text(d, "dzgroup")
    for name in GROUPS:
        X["dz_" + name.split()[0].replace("/", "") + name.split()[-1][:4]] = \
            (g == name.lower()).astype(float).where(g != "", np.nan)
    ca = _text(d, "ca")
    X["cancer"] = ca.map({"no": 0.0, "yes": 1.0, "metastatic": 2.0})
    # A do-not-resuscitate order counts only if it existed by day 3.
    dnr, day = _text(d, "dnr"), _num(d, "dnrday")
    early = dnr.eq("dnr before sadm") | (dnr.eq("dnr after sadm") & (day.isna() | (day <= 3)))
    X["dnr_by_day3"] = early.astype(float).where(dnr != "", np.nan)
    return X
