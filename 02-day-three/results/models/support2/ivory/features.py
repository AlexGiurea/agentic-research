"""Turns the spreadsheet columns into model inputs. Only things known by day 3 are used."""
import numpy as np
import pandas as pd

NUM = ["age", "num.co", "edu", "scoma", "aps", "hday", "diabetes", "dementia", "meanbp", "wblc",
       "hrt", "resp", "temp", "pafi", "alb", "bili", "crea", "sod", "ph", "glucose", "bun", "urine"]
DZ = ["ARF/MOSF w/Sepsis", "CHF", "COPD", "Cirrhosis", "Colon Cancer", "Coma", "Lung Cancer", "MOSF w/Malig"]
# Sensible limits, so a typing mistake cannot throw the answer far off
LIMITS = {"age": (18, 101), "num.co": (0, 9), "edu": (0, 31), "scoma": (0, 100), "aps": (0, 143),
          "hday": (1, 148), "meanbp": (0, 190), "wblc": (0, 130), "hrt": (0, 300), "resp": (0, 90),
          "temp": (31, 42), "pafi": (30, 900), "alb": (0.5, 6), "bili": (0.1, 55), "crea": (0.1, 15),
          "sod": (110, 181), "ph": (6.8, 7.8), "glucose": (0, 1100), "bun": (1, 300), "urine": (0, 9000)}


def text(df, col):
    if col not in df:
        return pd.Series([None] * len(df), index=df.index, dtype=object)
    s = df[col].astype(object)
    return s.where(s.isna(), s.astype(str).str.strip())


def number(df, col):
    if col not in df:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).astype(float)


def build(df):
    f = pd.DataFrame(index=df.index)
    for c in NUM:
        s = number(df, c)
        f[c] = s.clip(*LIMITS[c]) if c in LIMITS else s
    sex = text(df, "sex").str.lower()
    f["male"] = sex.map({"male": 1.0, "female": 0.0})
    dz = text(df, "dzgroup")
    for g in DZ:
        f["dz_" + g] = (dz == g).astype(float).where(dz.isin(DZ))
    f["ca"] = text(df, "ca").str.lower().map({"no": 0.0, "yes": 1.0, "metastatic": 2.0})
    # Need for help with daily activities: the family's answer, else the patient's own
    adls, adlp = number(df, "adls"), number(df, "adlp")
    f["adl"] = adls.fillna(adlp).clip(0, 7)
    # DNR order already in place by day 3. Later orders are in the future, so they count as "not in place".
    dnr = text(df, "dnr").str.lower()
    day = number(df, "dnrday")
    early = (dnr == "dnr before sadm") | ((dnr == "dnr after sadm") & (day <= 3))
    f["dnr_day3"] = early.astype(float).where(dnr.notna())
    return f
