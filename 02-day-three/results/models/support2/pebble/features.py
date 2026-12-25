"""Turns a table laid out like patients.csv into model inputs. Outcome columns are never used."""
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
    "dnr": ["no dnr", "dnr after sadm", "dnr before sadm"],
}


CLASS_OF = {"arf/mosf w/sepsis": "arf/mosf", "chf": "copd/chf/cirrhosis", "copd": "copd/chf/cirrhosis",
            "cirrhosis": "copd/chf/cirrhosis", "colon cancer": "cancer", "coma": "coma",
            "lung cancer": "cancer", "mosf w/malig": "arf/mosf"}


def make_features(df):
    # each row is converted on its own: no statistics are taken across patients
    cols = {}
    for c in NUMERIC:
        v = df[c] if c in df else pd.Series(np.nan, index=df.index)
        cols[c] = pd.to_numeric(v, errors="coerce").astype(float)
    for c, levels in CATEGORIES.items():
        v = df[c] if c in df else pd.Series(np.nan, index=df.index)
        v = v.astype("string").str.strip().str.lower()
        if c == "dzclass" and "dzgroup" in df:
            # the illness class follows from the illness, so an empty cell can be filled in
            group = df["dzgroup"].astype("string").str.strip().str.lower()
            v = v.mask(v.isna() | (v == ""), group.map(CLASS_OF).astype("string"))
        for level in levels:
            cols[f"{c}={level}"] = (v == level.lower()).fillna(False).astype(float)
    return pd.DataFrame(cols, index=df.index)


def fill_blanks(X, fill):
    """Give blank cells the stored typical value (only for the columns listed in `fill`)."""
    X = X.copy()
    # a whole yes/no group with nothing ticked means the cell was empty or unrecognised
    for c, levels in CATEGORIES.items():
        names = [f"{c}={level}" for level in levels]
        blank = X[names].sum(axis=1) == 0
        for n in names:
            X.loc[blank, n] = fill[n]
    for c, value in fill.items():
        if "=" not in c:
            X[c] = X[c].fillna(value)
    return X


def predict_from_model(df, model):
    """Average of a logistic regression and a LightGBM model, both stored in model.json."""
    import lightgbm as lgb
    X = fill_blanks(make_features(df), model["fill"])[model["columns"]].to_numpy()
    lr = model["logistic"]
    A = np.where(np.isnan(X), lr["median"], X)
    A = np.hstack([A, np.isnan(X[:, lr["indicator"]])])
    z = ((A - lr["mean"]) / lr["scale"]) @ np.array(lr["coef"]) + lr["intercept"]
    p_lr = 1 / (1 + np.exp(-z))
    p_gb = lgb.Booster(model_str=model["lightgbm"]).predict(X, num_threads=1)
    return (p_lr + p_gb) / 2
