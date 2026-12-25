# Columns that are known by day 3 of the hospital stay (the cut-off the person asked for).
# Left out on purpose: death, hospdead, slos, d.time (outcomes or later events);
# charges, totcst, totmcst (costs, only known later); avtisst (average over days 3-25);
# sfdm2 (from the 2-month follow-up); dnr and dnrday (DNR order timing may fall after day 3).
import pandas as pd

CAT = ["sex", "dzgroup", "dzclass", "income", "race", "ca"]
NUM = ["age", "num.co", "edu", "scoma", "aps", "hday", "diabetes", "dementia",
       "meanbp", "wblc", "hrt", "resp", "temp", "pafi", "alb", "bili", "crea", "sod",
       "ph", "glucose", "bun", "urine", "adlp", "adls", "adlsc"]

def make_features(df):
    X = pd.DataFrame(index=df.index)
    for c in CAT:
        X[c] = df[c].astype("string").str.strip() if c in df else pd.Series(pd.NA, index=df.index, dtype="string")
        X[c] = X[c].astype(object).where(X[c].notna(), None)
    for c in NUM:
        X[c] = pd.to_numeric(df[c], errors="coerce") if c in df else float("nan")
    return X[CAT + NUM]
