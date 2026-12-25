"""Predict the chance a hospital patient is alive 6 months (182 days) after study entry,
using only information that is known by day 3.

Usage: python3 predict.py new_patients.csv out.csv
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import joblib

HERE = os.path.dirname(os.path.abspath(__file__))

# Day-3 information only. Excluded on purpose: death, d.time, hospdead, slos (outcome or
# later-in-stay), charges/totcst/totmcst (costs known after discharge), avtisst (days 3-25),
# sfdm2 (built from the 2-month follow-up survey), dnr/dnrday ("after study admission" timing
# is unknown), dzclass (duplicate of dzgroup).
NUM = ['age', 'num.co', 'edu', 'scoma', 'aps', 'hday', 'meanbp', 'wblc', 'hrt', 'resp', 'temp', 'pafi',
       'alb', 'bili', 'crea', 'sod', 'ph', 'glucose', 'bun', 'urine', 'adlp', 'adls', 'adlsc',
       'diabetes', 'dementia', 'dnr_before']
CAT = ['sex', 'dzgroup', 'income', 'race', 'ca']


def _col(df, name):
    if name in df.columns:
        return df[name]
    return pd.Series([np.nan] * len(df), index=df.index)


def features(df):
    X = pd.DataFrame(index=df.index)
    for c in NUM:
        if c == 'dnr_before':
            X[c] = (_col(df, 'dnr').astype('object') == 'dnr before sadm').astype(float)
        else:
            X[c] = pd.to_numeric(_col(df, c), errors='coerce')
    for c in CAT:
        s = _col(df, c)
        X[c] = s.where(s.notna(), 'missing').astype(str).str.strip()
    return X


def load_models():
    return [joblib.load(os.path.join(HERE, f)) for f in
            ('model_logreg.joblib', 'model_lgbm.joblib', 'model_hgb.joblib')]


def predict_proba(df, models=None):
    models = models or load_models()
    X = features(df)
    p = np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)
    return np.clip(p, 0.0, 1.0)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('usage: python3 predict.py new_patients.csv out.csv')
    new = pd.read_csv(sys.argv[1], low_memory=False)
    out = pd.DataFrame({'p_alive_6m': predict_proba(new) if len(new) else []})
    out.to_csv(sys.argv[2], index=False)
