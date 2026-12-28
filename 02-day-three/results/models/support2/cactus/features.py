"""Turns the spreadsheet into model inputs. Only facts known by day 3 are used.

Deliberately NOT read: death, d.time, hospdead, slos, sfdm2 (outcomes / later follow-up),
charges, totcst, totmcst, avtisst (totals over the whole stay, days 3-25),
and any do-not-resuscitate order dated after day 3.
"""
import numpy as np
import pandas as pd

DZ = ["ARF/MOSF w/Sepsis", "CHF", "COPD", "Cirrhosis", "Colon Cancer",
      "Coma", "Lung Cancer", "MOSF w/Malig"]
DZ_CLASS = {"ARF/MOSF w/Sepsis": "ARF/MOSF", "MOSF w/Malig": "ARF/MOSF", "CHF": "COPD/CHF/Cirrhosis",
            "COPD": "COPD/CHF/Cirrhosis", "Cirrhosis": "COPD/CHF/Cirrhosis",
            "Colon Cancer": "Cancer", "Lung Cancer": "Cancer", "Coma": "Coma"}
NUM = ["age", "num.co", "scoma", "aps", "hday", "diabetes", "dementia", "meanbp", "wblc",
       "hrt", "resp", "temp", "pafi", "alb", "bili", "crea", "sod", "ph", "glucose", "bun", "urine"]
# plausible limits, so that a typing slip cannot dominate the answer
LIM = {"age": (18, 105), "num.co": (0, 9), "scoma": (0, 100), "aps": (0, 150), "hday": (1, 150),
       "meanbp": (0, 200), "wblc": (0, 130), "hrt": (0, 300), "resp": (0, 90), "temp": (30, 43),
       "pafi": (20, 900), "alb": (0.4, 7), "bili": (0.1, 60), "crea": (0.1, 25), "sod": (105, 185),
       "ph": (6.7, 7.9), "glucose": (1, 1100), "bun": (1, 300), "urine": (0, 10000)}


def text(df, c, lower=False):
    if c not in df:
        return pd.Series("", index=df.index, dtype=object)
    v = [("" if pd.isna(x) else str(x).strip()) for x in df[c]]
    return pd.Series([x.lower() for x in v] if lower else v, index=df.index, dtype=object)


def num(df, c):
    if c not in df:
        return pd.Series(np.nan, index=df.index, dtype=float)
    s = pd.to_numeric(df[c], errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    return s.clip(*LIM[c]) if c in LIM else s


def build(df, prior):
    """prior: disease-group frequencies from training, used when the diagnosis is blank."""
    X = pd.DataFrame(index=df.index)
    for c in NUM:
        X[c] = num(df, c)
    X["male"] = text(df, "sex", True).map({"male": 1.0, "female": 0.0}).astype(float)
    dz, cl = text(df, "dzgroup"), text(df, "dzclass")
    known = dz.isin(DZ)
    for g in DZ:
        share = cl.map(lambda k, g=g: prior[g] / sum(prior[h] for h in DZ if DZ_CLASS[h] == k)
                       if k == DZ_CLASS[g] else (0.0 if k in DZ_CLASS.values() else prior[g]))
        X["dz_" + g] = np.where(known, (dz == g).astype(float), share.astype(float))
    X["cancer"] = text(df, "ca", True).map({"no": 0.0, "yes": 1.0, "metastatic": 2.0}).astype(float)
    # DNR order in place by day 3. An order with a later or missing date does not count.
    dnr, day = text(df, "dnr", True), num(df, "dnrday")
    X["dnr_before"] = ((dnr == "dnr before sadm") | (day <= 0)).astype(float)
    X["dnr_day1_3"] = ((dnr == "dnr after sadm") & (day > 0) & (day <= 3)).astype(float)
    # need for help with daily living: relative's answer, else the patient's own
    adls, adlp = num(df, "adls").clip(0, 7), num(df, "adlp").clip(0, 7)
    X["adl"] = adls.fillna(adlp)
    return X
