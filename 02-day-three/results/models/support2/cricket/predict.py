"""Chance of being alive 182 days after study entry, predicted on day 3.
Usage: python3 predict.py new_patients.csv out.csv"""
import os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
GROUPS = {"ARF/MOSF w/Sepsis": "ARF/MOSF", "MOSF w/Malig": "ARF/MOSF", "CHF": "COPD/CHF/Cirrhosis",
          "COPD": "COPD/CHF/Cirrhosis", "Cirrhosis": "COPD/CHF/Cirrhosis", "Colon Cancer": "Cancer",
          "Lung Cancer": "Cancer", "Coma": "Coma"}
NUM = ["age", "num.co", "scoma", "aps", "hday", "meanbp", "wblc", "hrt", "resp", "temp", "pafi", "alb",
       "bili", "crea", "sod", "ph", "glucose", "bun", "urine"]
# These may stay empty (the model learned from rows where they were empty);
# any other empty cell is filled with the typical value for the disease group.
MAY_BE_EMPTY = ["pafi", "alb", "bili", "ph", "glucose", "bun", "urine"]


def text(df, col):
    if col not in df:
        return pd.Series("", index=df.index)
    return df[col].astype("object").where(df[col].notna(), "").astype(str).str.strip()


def number(df, col):
    if col not in df:
        return pd.Series(np.nan, index=df.index)
    return pd.to_numeric(df[col], errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)


def features(df):
    """Only things known by day 3. Outcome, stay length, costs, average care intensity (days 3-25),
    2-month function and any do-not-resuscitate order after day 3 are never read into the model."""
    f = pd.DataFrame({c: number(df, c) for c in NUM + ["diabetes", "dementia"]}, index=df.index)
    f["male"] = text(df, "sex").str.lower().map({"male": 1.0, "female": 0.0})
    f["ca"] = text(df, "ca").str.lower().map({"no": 0.0, "yes": 1.0, "metastatic": 2.0})
    dnr, day = text(df, "dnr").str.lower(), number(df, "dnrday")
    f["dnr_pre"] = (dnr == "dnr before sadm").astype(float)
    f["dnr_by_day3"] = ((dnr == "dnr before sadm") | ((dnr == "dnr after sadm") & (day <= 3))).astype(float)
    # Rounded, so the model cannot tell imputed scores from interviews that were done after day 3.
    f["adl"] = number(df, "adlsc").fillna(number(df, "adls")).fillna(number(df, "adlp")).round()
    f["group"] = text(df, "dzgroup")
    return f


def matrix(f, group, stats):
    """Numeric matrix with every row taken to belong to the disease group given in `group`."""
    X = f.drop(columns="group").copy()
    for c, (lo, hi) in stats["clip"].items():
        X[c] = X[c].clip(lo, hi)
    for c, by_group in stats["fill"].items():
        X[c] = X[c].fillna(group.map(by_group))
    for g in GROUPS:
        X["dz_" + g.replace(" ", "_")] = (group == g).astype(float)
    return X


def score(df, m):
    f = features(df)
    known = f["group"].isin(list(GROUPS))
    cls = text(df, "dzclass")

    def run(rows, group):
        X = matrix(f.loc[rows], group, m["stats"])
        return np.mean([k.predict_proba(X)[:, 1] for k in m["models"]], axis=0)

    p = pd.Series(np.nan, index=f.index)
    if known.any():
        p[known] = run(known, f.loc[known, "group"])
    # Disease group empty: average over the groups it could be, weighted by how common they are.
    if (~known).any():
        idx = f.index[~known]
        total, weight = np.zeros(len(idx)), np.zeros(len(idx))
        for g, c in GROUPS.items():
            fits = ~cls[idx].isin(list(GROUPS.values())) | (cls[idx] == c)
            w = m["stats"]["freq"][g] * fits.to_numpy(float)
            total += w * run(idx, pd.Series(g, index=idx))
            weight += w
        p[idx] = total / weight
    return p.clip(0.005, 0.995).to_numpy()


def main():
    df = pd.read_csv(sys.argv[1])
    df = df.reset_index(drop=True)
    p = score(df, joblib.load(os.path.join(HERE, "model.joblib"))) if len(df) else []
    pd.DataFrame({"p_alive_6m": p}).to_csv(sys.argv[2], index=False)


if __name__ == "__main__":
    main()
