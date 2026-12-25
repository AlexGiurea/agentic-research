# Shared feature preparation for training (train.py) and prediction (predict.py).
import numpy as np
import pandas as pd

# Columns that describe what happens during or after the stay, or that record
# the outcome itself. They are dropped so the model only uses what is known
# early in the stay (no leakage).
#   death, d.time      : the outcome
#   hospdead           : death in hospital (outcome)
#   slos               : days to discharge (happens after the stay starts)
#   charges, totcst, totmcst : costs, only known at the end
#   avtisst            : average TISS over days 3-25 (future information)
#   dnrday             : days until DNR order (can be after admission)
#   sfdm2              : functional status at 2 months (contains follow-up outcome)
DROP_COLS = ["death", "d.time", "hospdead", "slos", "charges", "totcst",
             "totmcst", "avtisst", "dnrday", "sfdm2"]

NUM_COLS = ["age", "num.co", "edu", "scoma", "aps", "hday", "diabetes",
            "dementia", "meanbp", "wblc", "hrt", "resp", "temp", "pafi", "alb",
            "bili", "crea", "sod", "ph", "glucose", "bun", "urine", "adlp",
            "adls", "adlsc"]

CAT_LEVELS = {
    "sex": ["female", "male"],
    "dzgroup": ["ARF/MOSF w/Sepsis", "CHF", "COPD", "Cirrhosis", "Colon Cancer",
                "Coma", "Lung Cancer", "MOSF w/Malig"],
    "dzclass": ["ARF/MOSF", "COPD/CHF/Cirrhosis", "Cancer", "Coma"],
    "income": ["$11-$25k", "$25-$50k", ">$50k", "under $11k"],
    "race": ["asian", "black", "hispanic", "other", "white"],
    "ca": ["metastatic", "no", "yes"],
    "dnr": ["dnr after sadm", "dnr before sadm", "no dnr"],
}


def encode(df):
    """Turn a patient table into a numeric feature table. Works on any subset
    of columns; missing columns and empty cells become NaN."""
    out = pd.DataFrame(index=df.index)
    for c in NUM_COLS:
        if c in df.columns:
            out[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            out[c] = np.nan
    for c, levels in CAT_LEVELS.items():
        raw = df[c].astype("string").str.strip() if c in df.columns else None
        for lev in levels:
            col = f"{c}={lev}"
            if raw is None:
                out[col] = np.nan
            else:
                out[col] = np.where(raw.isna(), np.nan,
                                    (raw == lev).astype(float))
    return out


def labels(df):
    """1 = alive 182 days after study entry, 0 = died before day 182."""
    died_early = (df["death"] == 1) & (df["d.time"] < 182)
    return (~died_early).astype(int)
