"""Shared feature preparation for predict.py, training and the web page."""
import numpy as np
import pandas as pd

NUMERIC = ["age", "num.co", "edu", "scoma", "aps", "hday", "diabetes", "dementia", "dnrday",
           "meanbp", "wblc", "hrt", "resp", "temp", "pafi", "alb", "bili", "crea", "sod", "ph",
           "glucose", "bun", "urine", "adlp", "adls", "adlsc"]
CATEGORIES = {
    "sex": ["female", "male"],
    "dzgroup": ["ARF/MOSF w/Sepsis", "CHF", "COPD", "Cirrhosis", "Colon Cancer", "Coma",
                "Lung Cancer", "MOSF w/Malig"],
    "dzclass": ["ARF/MOSF", "COPD/CHF/Cirrhosis", "Cancer", "Coma"],
    "income": ["under $11k", "$11-$25k", "$25-$50k", ">$50k"],
    "race": ["asian", "black", "hispanic", "other", "white"],
    "ca": ["no", "yes", "metastatic"],
    "dnr": ["no dnr", "dnr before sadm", "dnr after sadm"],
}


def features(df):
    """One row in, one row out; nothing depends on the other patients. death and d.time are never read."""
    out = {}
    for c in NUMERIC:
        out[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    for c, levels in CATEGORIES.items():
        s = df[c].astype("string").str.strip() if c in df else pd.Series(pd.NA, index=df.index, dtype="string")
        for i, level in enumerate(levels):
            # all zeros means "not recorded"
            out[f"{c}={level}"] = (s == level).fillna(False).astype(float)
    return pd.DataFrame(out, index=df.index).astype(float)


LOG = ["bili", "crea", "bun", "wblc", "glucose", "urine", "hday", "pafi"]
DEV = {"meanbp": 80, "hrt": 90, "resp": 20, "temp": 37, "sod": 138, "ph": 7.4, "wblc": 10}


def prepare(df, fill):
    """Fill the columns that are almost never empty in training with their typical value."""
    return features(df).fillna(value=fill)


def lr_matrix(X, lr):
    X = X.copy()
    for c in LOG:
        X["log_" + c] = np.log1p(X[c].clip(lower=0))
    for c, n in DEV.items():
        X["dev_" + c] = (X[c] - n).abs()
    A = X[lr["columns"]].to_numpy()
    miss = np.isnan(X[lr["indicators"]].to_numpy()).astype(float)
    A = np.where(np.isnan(A), np.array(lr["median"]), A)
    return (np.hstack([A, miss]) - np.array(lr["mean"])) / np.array(lr["scale"])


def tree_sum(A, trees):
    """A: rows x columns array. trees: [feature, threshold, missing_goes_left, left, right] or a number."""
    out = np.zeros(len(A))
    for i, row in enumerate(A.tolist()):
        total = 0.0
        for node in trees:
            while isinstance(node, list):
                f, thr, miss_left, left, right = node
                v = row[f]
                if v != v:  # empty
                    if miss_left is None:
                        v = 0.0
                    else:
                        node = left if miss_left else right
                        continue
                node = left if v <= thr else right
            total += node
        out[i] = total
    return out


def predict(df, model):
    X = prepare(df, model["fill"])
    lr = model["lr"]
    p_lr = 1 / (1 + np.exp(-(lr_matrix(X, lr) @ np.array(lr["coef"]) + lr["intercept"])))
    A = X[model["columns"]].to_numpy()
    p_a = 1 / (1 + np.exp(-tree_sum(A, model["trees_direct"])))
    A2 = np.hstack([A, np.full((len(A), 1), 182.0)])
    p_b = 1 / (1 + np.exp(-tree_sum(A2, model["trees_horizon"])))
    return (p_lr + p_a + p_b) / 3
