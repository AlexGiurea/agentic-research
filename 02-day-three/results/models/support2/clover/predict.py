#!/usr/bin/env python3
"""Six-month survival predictor for very sick hospital patients.

Usage:
    python3 predict.py new_patients.csv out.csv     # score new patients
    python3 predict.py --train                      # (re)build model.pkl from patients.csv
    python3 predict.py --evaluate                   # 5-fold cross-validation report

Output file has one column, p_alive_6m: the estimated chance (0 to 1) that the
patient is still alive 182 days after the day the measurements were taken.

Each row is scored on its own. Empty cells are fine.
"""
import os
import pickle
import sys
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_CSV = os.path.join(HERE, "patients.csv")
MODEL_PATH = os.path.join(HERE, "model.pkl")
HORIZON_DAYS = 182

OUTCOME_COLS = ["death", "d.time"]          # outcomes: never used as inputs
CAT_COLS = ["sex", "dzgroup", "dzclass", "income", "race", "dnr", "ca"]
NUM_COLS = [
    "age", "num.co", "edu", "scoma", "aps", "hday", "diabetes", "dementia",
    "dnrday", "meanbp", "wblc", "hrt", "resp", "temp", "pafi", "alb", "bili",
    "crea", "sod", "ph", "glucose", "bun", "urine", "adlp", "adls", "adlsc",
]
ZERO_MEANS_MISSING = ["meanbp", "wblc", "hrt", "resp"]   # a recorded 0 is a blank
MISSING_FLAG_THRESHOLD = 0.05


def _clean_numeric(df, col):
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index)


def build_features(df, spec):
    """Turn raw rows into the model's input matrix, using the training-time spec."""
    X = pd.DataFrame(index=df.index)
    for c in NUM_COLS:
        X[c] = _clean_numeric(df, c)
    for c in ZERO_MEANS_MISSING:
        X.loc[X[c] == 0, c] = np.nan
    X.loc[X["temp"] <= 0, "temp"] = np.nan
    for c in CAT_COLS:
        if c in df.columns:
            s = df[c].map(lambda v: str(v).strip() if pd.notna(v) else "")
        else:
            s = pd.Series("", index=df.index)
        for level in spec["levels"][c]:
            X[f"{c}={level}"] = (s == level).astype(float)
    for c in spec["miss_flags"]:
        X[c + "_missing"] = X[c].isna().astype(float)
    return X.reindex(columns=spec["columns"]).astype(float)


def _make_spec(df):
    """Record the category levels, missing-flag columns and final column order from training data."""
    levels = {}
    for c in CAT_COLS:
        levels[c] = sorted({str(v).strip() for v in df[c].dropna()})
    tmp = pd.DataFrame(index=df.index)
    for c in NUM_COLS:
        tmp[c] = _clean_numeric(df, c)
    for c in ZERO_MEANS_MISSING:
        tmp.loc[tmp[c] == 0, c] = np.nan
    tmp.loc[tmp["temp"] <= 0, "temp"] = np.nan
    miss_flags = [c for c in NUM_COLS if tmp[c].isna().mean() > MISSING_FLAG_THRESHOLD]
    columns = list(NUM_COLS)
    for c in CAT_COLS:
        columns += [f"{c}={lvl}" for lvl in levels[c]]
    columns += [c + "_missing" for c in miss_flags]
    return {"levels": levels, "miss_flags": miss_flags, "columns": columns}


def _make_models():
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import lightgbm as lgb

    lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                       LogisticRegression(C=0.5, max_iter=5000))
    gbm = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.01, num_leaves=7,
                             min_child_samples=40, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.7, reg_lambda=5, n_jobs=1,
                             random_state=0, verbose=-1)
    return lr, gbm


def _labels(df):
    return (df["d.time"] > HORIZON_DAYS).astype(int).values


def train_models(df):
    spec = _make_spec(df)
    X = build_features(df, spec).values
    y = _labels(df)
    lr, gbm = _make_models()
    lr.fit(X, y)
    gbm.fit(X, y)
    return {"spec": spec, "lr": lr, "gbm": gbm}


def predict_frame(model, df):
    X = build_features(df, model["spec"]).values
    p = 0.5 * model["lr"].predict_proba(X)[:, 1] + 0.5 * model["gbm"].predict_proba(X)[:, 1]
    return np.clip(p, 0.0, 1.0)


def load_or_train():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    model = train_models(pd.read_csv(TRAIN_CSV))
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    return model


def main(argv):
    if len(argv) == 2 and argv[1] == "--train":
        model = train_models(pd.read_csv(TRAIN_CSV))
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(model, f)
        print("saved", MODEL_PATH)
        return 0
    if len(argv) == 2 and argv[1] == "--evaluate":
        from sklearn.metrics import accuracy_score, roc_auc_score
        from sklearn.model_selection import StratifiedKFold
        df = pd.read_csv(TRAIN_CSV)
        y = _labels(df)
        p = np.zeros(len(df))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(df, y):
            m = train_models(df.iloc[tr])
            p[te] = predict_frame(m, df.iloc[te])
        print(f"5-fold CV  AUC {roc_auc_score(y, p):.4f}  accuracy@0.5 {accuracy_score(y, p >= 0.5):.4f}")
        return 0
    if len(argv) != 3:
        print(__doc__)
        return 2
    in_path, out_path = argv[1], argv[2]
    new = pd.read_csv(in_path, dtype=str, keep_default_na=True)
    model = load_or_train()
    p = predict_frame(model, new) if len(new) else np.array([])
    pd.DataFrame({"p_alive_6m": p}).to_csv(out_path, index=False)
    print(f"wrote {len(p)} predictions to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
