"""Predict the chance that a diabetes hospital patient is back in hospital within 30 days.

Usage: python3 predict.py new_patients.csv out.csv
Needs model.txt and categories.json saved in this folder (made by train.py).
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

DRUG_COLS = ['metformin', 'repaglinide', 'nateglinide', 'chlorpropamide', 'glimepiride', 'acetohexamide',
             'glipizide', 'glyburide', 'tolbutamide', 'pioglitazone', 'rosiglitazone', 'acarbose', 'miglitol',
             'troglitazone', 'tolazamide', 'examide', 'citoglipton', 'insulin', 'glyburide-metformin',
             'glipizide-metformin', 'glimepiride-pioglitazone', 'metformin-rosiglitazone', 'metformin-pioglitazone']
CAT_COLS = ['gender', 'payer_code', 'medical_specialty']  # race deliberately not used
ID_COLS = ['admission_type_id', 'discharge_disposition_id', 'admission_source_id']
NUM_COLS = ['time_in_hospital', 'num_lab_procedures', 'num_procedures', 'num_medications',
            'number_outpatient', 'number_emergency', 'number_inpatient', 'number_diagnoses']
DIAG_COLS = ['diag_1', 'diag_2', 'diag_3']
DRUG_MAP = {'No': 0, 'Steady': 1, 'Down': 2, 'Up': 3}
GLU_MAP = {'None': 0, 'Norm': 1, '>200': 2, '>300': 3}
A1C_MAP = {'None': 0, 'Norm': 1, '>7': 2, '>8': 3}
ALL_INPUT_COLS = ['race', 'gender', 'age', 'weight'] + ID_COLS + NUM_COLS + DIAG_COLS + \
    ['max_glu_serum', 'A1Cresult'] + DRUG_COLS + ['change', 'diabetesMed', 'payer_code', 'medical_specialty']


def _bracket_mid(s):
    m = re.match(r'\s*\[(\d+)\s*-\s*(\d+)\)', str(s))
    return (int(m.group(1)) + int(m.group(2))) / 2 if m else np.nan


def _diag(s):
    s = str(s).strip()
    if s in ('', '?', 'nan', 'None'):
        return np.nan
    if s.startswith('V'):
        return 1000.0 + (float(s[1:]) if s[1:] else 0.0)
    if s.startswith('E'):
        return 2000.0 + (float(s[1:]) if s[1:] else 0.0)
    try:
        return float(s)
    except ValueError:
        return np.nan


def build_features(df, cat_levels):
    """df: raw rows as strings (empty cells allowed). Each row is handled on its own."""
    df = df.copy()
    for c in ALL_INPUT_COLS:
        if c not in df.columns:
            df[c] = ''
        df[c] = df[c].fillna('').astype(str).str.strip()
    out = pd.DataFrame(index=df.index)
    out['age'] = df['age'].map(_bracket_mid)
    out['weight'] = df['weight'].map(_bracket_mid)
    for c in ID_COLS + NUM_COLS:
        out[c] = pd.to_numeric(df[c], errors='coerce')
    for c in DIAG_COLS:
        out[c] = df[c].map(_diag)
    out['max_glu_serum'] = df['max_glu_serum'].map(GLU_MAP)
    out['A1Cresult'] = df['A1Cresult'].map(A1C_MAP)
    dr = df[DRUG_COLS].apply(lambda col: col.map(DRUG_MAP))
    out['n_drugs_prescribed'] = (dr > 0).sum(axis=1)
    out['n_drugs_changed'] = dr.isin([2, 3]).sum(axis=1)
    out['n_drugs_up'] = (dr == 3).sum(axis=1)
    out['insulin'] = dr['insulin']
    out['metformin'] = dr['metformin']
    out['change'] = (df['change'] == 'Ch').astype(float).where(df['change'].isin(['Ch', 'No']))
    out['diabetesMed'] = (df['diabetesMed'] == 'Yes').astype(float).where(df['diabetesMed'].isin(['Yes', 'No']))
    for c in CAT_COLS:
        levels = cat_levels[c]
        out[c] = pd.Categorical(df[c].where(df[c].isin(levels)), categories=levels)
    return out


def main():
    if len(sys.argv) != 3:
        sys.exit('usage: python3 predict.py new_patients.csv out.csv')
    import lightgbm as lgb
    with open(os.path.join(HERE, 'categories.json')) as f:
        cat_levels = json.load(f)
    booster = lgb.Booster(model_file=os.path.join(HERE, 'model.txt'))
    raw = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False)
    X = build_features(raw, cat_levels)
    X = X[booster.feature_name()] if set(booster.feature_name()) <= set(X.columns) else X
    p = booster.predict(X, num_threads=1)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    pd.DataFrame({'p_back_30d': p}).to_csv(sys.argv[2], index=False, float_format='%.6f')


if __name__ == '__main__':
    main()
