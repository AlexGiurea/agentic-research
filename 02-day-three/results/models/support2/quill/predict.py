"""Predict the chance that a very ill hospital patient is alive after 182 days.

Usage:  python3 predict.py new_patients.csv out.csv

Reads the new patients (same columns as patients.csv; any cell may be empty),
and writes out.csv with one column, p_alive_6m (a number from 0 to 1), one row
per patient in the same order. Each patient is scored on their own.
The trained models are in model.joblib in this folder.
"""
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))

CATS = {
    'sex': ['female', 'male'],
    'dzgroup': ['ARF/MOSF w/Sepsis', 'CHF', 'COPD', 'Cirrhosis', 'Colon Cancer', 'Coma', 'Lung Cancer', 'MOSF w/Malig'],
    'dzclass': ['ARF/MOSF', 'COPD/CHF/Cirrhosis', 'Cancer', 'Coma'],
    'income': ['$11-$25k', '$25-$50k', '>$50k', 'under $11k'],
    'race': ['asian', 'black', 'hispanic', 'other', 'white'],
    'ca': ['metastatic', 'no', 'yes'],
    'dnr': ['dnr after sadm', 'dnr before sadm', 'no dnr'],
}
NUMS = ['age', 'num.co', 'edu', 'scoma', 'aps', 'hday', 'diabetes', 'dementia', 'dnrday', 'meanbp',
        'wblc', 'hrt', 'resp', 'temp', 'pafi', 'alb', 'bili', 'crea', 'sod', 'ph', 'glucose', 'bun',
        'urine', 'adlp', 'adls', 'adlsc']
MISSING_FLAG = ['wblc', 'pafi', 'alb', 'bili', 'crea', 'ph', 'glucose', 'bun', 'urine', 'adlp', 'adls', 'edu', 'dnrday']
ZERO_IS_MISSING = ['meanbp', 'hrt', 'resp', 'temp', 'wblc', 'pafi', 'alb', 'crea', 'sod', 'ph', 'glucose', 'bun']


def build(df):
    """Turn the raw patient table into the numeric feature table the models expect."""
    out = pd.DataFrame(index=df.index)
    for c in NUMS:
        if c in df.columns:
            out[c] = pd.to_numeric(df[c], errors='coerce').astype(float)
        else:
            out[c] = np.nan
    for c in MISSING_FLAG:
        out[c + '_missing'] = out[c].isna().astype(float)
    for c in ZERO_IS_MISSING:
        out.loc[out[c] <= 0, c] = np.nan
    for c, levels in CATS.items():
        if c in df.columns:
            s = df[c].astype(str).str.strip()
        else:
            s = pd.Series('nan', index=df.index)
        for lv in levels:
            out[f'{c}={lv}'] = (s == lv).astype(float)
        out[f'{c}=missing'] = (~s.isin(levels)).astype(float)
    return out


def main():
    if len(sys.argv) != 3:
        sys.exit('Usage: python3 predict.py new_patients.csv out.csv')
    new = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=True)
    bundle = joblib.load(os.path.join(HERE, 'model.joblib'))
    X = build(new)[bundle['columns']]
    p_lr = bundle['lr'].predict_proba(X)[:, 1]
    p_gb = bundle['gb'].predict_proba(X)[:, 1]
    p = np.clip((p_lr + p_gb) / 2, 0.0, 1.0)
    pd.DataFrame({'p_alive_6m': p}).to_csv(sys.argv[2], index=False)


if __name__ == '__main__':
    main()
