"""Chance that a very ill hospital patient is alive after six months (182 days).

Usage:  python3 predict.py new_patients.csv out.csv

Uses only what is known by day 3 of the hospital study. Columns that are only known later
(death, hospdead, d.time, slos, sfdm2, dnr orders after day 3, avtisst and the cost columns)
are ignored even when they are filled in. Any cell, or a whole column, may be empty.
"""
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NUMERIC = ("age num.co scoma aps hday diabetes dementia meanbp wblc hrt resp temp pafi alb bili "
           "crea sod ph glucose bun urine edu adlp adls").split()
GROUPS = ["ARF/MOSF w/Sepsis", "CHF", "COPD", "Cirrhosis", "Colon Cancer", "Coma", "Lung Cancer", "MOSF w/Malig"]
CLASSES = ["ARF/MOSF", "COPD/CHF/Cirrhosis", "Cancer", "Coma"]
CLASS_OF = dict(zip(GROUPS, [CLASSES[i] for i in (0, 1, 1, 1, 2, 3, 2, 0)]))
FEATURES = (NUMERIC + ["female", "ca", "dnr3"] + [f"group{i}" for i in range(8)] + [f"class{i}" for i in range(4)])


def features(d):
    def num(c):
        return pd.to_numeric(d[c], errors="coerce").astype(float) if c in d else pd.Series(np.nan, d.index)

    def text(c):
        return d[c].astype("string").str.strip().astype(object) if c in d else pd.Series(None, d.index, dtype=object)

    X = pd.DataFrame({c: num(c) for c in NUMERIC}, index=d.index)
    X["alb"] = X["alb"].clip(upper=6)  # one impossible value (29) in the spreadsheet
    X["female"] = text("sex").map({"female": 1.0, "male": 0.0}).astype(float)
    X["ca"] = text("ca").map({"no": 0.0, "yes": 1.0, "metastatic": 2.0}).astype(float)
    # Do-not-resuscitate order in place by day 3 (later orders are not known yet on day 3)
    dnr, day = text("dnr"), num("dnrday")
    X["dnr3"] = np.where(dnr == "no dnr", 0.0, np.where(dnr == "dnr before sadm", 1.0, np.where(
        (dnr == "dnr after sadm") & day.notna(), (day <= 3) * 1.0, np.nan)))
    group = text("dzgroup").where(lambda s: s.isin(GROUPS))
    cls = text("dzclass").where(lambda s: s.isin(CLASSES)).fillna(group.map(CLASS_OF))
    for i, g in enumerate(GROUPS):
        X[f"group{i}"] = np.where(group.isna(), np.nan, (group == g) * 1.0)
    for i, c in enumerate(CLASSES):
        X[f"class{i}"] = np.where(cls.isna(), np.nan, (cls == c) * 1.0)
    return X[FEATURES].astype(float)


def main(src, dst):
    import lightgbm as lgb
    d = pd.read_csv(src)
    model = lgb.Booster(model_file=os.path.join(HERE, "model.txt"))
    p = model.predict(features(d), num_threads=1) if len(d) else []
    pd.DataFrame({"p_alive_6m": p}).to_csv(dst, index=False)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python3 predict.py new_patients.csv out.csv")
    main(sys.argv[1], sys.argv[2])
