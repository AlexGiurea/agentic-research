#!/usr/bin/env python3
"""Predict the chance a patient is alive 6 months (182 days) after admission.

Usage: python3 predict.py new_patients.csv out.csv
Uses model.joblib saved in the same folder as this script (made by train_final.py).
Each patient is scored on their own row only. Empty cells are allowed.
"""
import os
import sys
import numpy as np
import pandas as pd
import joblib

HERE = os.path.dirname(os.path.abspath(__file__))
OUTCOME_COLS = ['death', 'd.time', 'dzclass']  # outcome columns and a duplicate of dzgroup; never used as inputs
CAT_COLS = ['sex', 'dzgroup', 'income', 'race', 'ca', 'dnr']
NUM_COLS = ['age', 'num.co', 'edu', 'scoma', 'aps', 'hday', 'diabetes', 'dementia', 'dnrday', 'meanbp', 'wblc',
            'hrt', 'resp', 'temp', 'pafi', 'alb', 'bili', 'crea', 'sod', 'ph', 'glucose', 'bun', 'urine',
            'adlp', 'adls', 'adlsc']


def clean(df, cat_levels):
    """Turn a raw patient table into model inputs, using the category levels seen in training."""
    df = df.drop(columns=[c for c in OUTCOME_COLS if c in df.columns]).copy()
    for c in NUM_COLS:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors='coerce')
    for c in CAT_COLS:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = df[c].astype(object).where(df[c].notna(), None)
        df[c] = pd.Categorical(df[c].map(lambda v: None if v is None else str(v).strip()),
                               categories=cat_levels[c])
    return df


def dummies(df, cat_levels, cols):
    base = df[NUM_COLS].astype(float)
    parts = [base]
    for c in CAT_COLS:
        d = pd.get_dummies(df[c].astype(object).fillna('__missing__'), prefix=c).astype(float)
        parts.append(d)
    out = pd.concat(parts, axis=1)
    return out.reindex(columns=cols, fill_value=0.0)


def predict_frame(raw, bundle):
    cat_levels = bundle['cat_levels']
    X_tree = clean(raw, cat_levels)[NUM_COLS + CAT_COLS]
    p_tree = bundle['lgb'].predict_proba(X_tree)[:, 1]
    X_lin = dummies(clean(raw, cat_levels), cat_levels, bundle['lin_cols'])
    p_lin = bundle['lin'].predict_proba(X_lin)[:, 1]
    p = 0.5 * p_tree + 0.5 * p_lin
    return np.clip(p, 0.0, 1.0)


def main():
    if len(sys.argv) != 3:
        sys.exit('usage: python3 predict.py new_patients.csv out.csv')
    bundle = joblib.load(os.path.join(HERE, 'model.joblib'))
    raw = pd.read_csv(sys.argv[1], low_memory=False)
    if len(raw) == 0:
        pd.DataFrame({'p_alive_6m': []}).to_csv(sys.argv[2], index=False)
        return
    p = predict_frame(raw.reset_index(drop=True), bundle)
    pd.DataFrame({'p_alive_6m': np.round(p, 6)}).to_csv(sys.argv[2], index=False)


if __name__ == '__main__':
    main()
