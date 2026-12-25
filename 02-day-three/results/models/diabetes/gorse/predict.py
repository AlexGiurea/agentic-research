#!/usr/bin/env python3
"""Predict the chance that a diabetes patient is back in hospital within 30 days.

Usage:  python3 predict.py new_patients.csv out.csv

Reads new_patients.csv (same layout as patients.csv; any cell may be empty)
and writes out.csv with one column, p_back_30d, one row per hospital stay,
in the same order. Each row is scored on its own. Uses only the files saved
in this folder: model.txt (the trained model) and features.json (the list of
input columns and category levels learned from patients.csv).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

DRUGS = [
    'metformin', 'repaglinide', 'nateglinide', 'chlorpropamide', 'glimepiride',
    'acetohexamide', 'glipizide', 'glyburide', 'tolbutamide', 'pioglitazone',
    'rosiglitazone', 'acarbose', 'miglitol', 'troglitazone', 'tolazamide',
    'examide', 'citoglipton', 'insulin', 'glyburide-metformin',
    'glipizide-metformin', 'glimepiride-pioglitazone', 'metformin-rosiglitazone',
    'metformin-pioglitazone',
]
DRUG_CODE = {'No': 0, 'Steady': 1, 'Up': 2, 'Down': 3}
GLU_CODE = {'None': 0, 'Norm': 1, '>200': 2, '>300': 3}
A1C_CODE = {'None': 0, 'Norm': 1, '>7': 2, '>8': 3}
NUMERIC = [
    'time_in_hospital', 'num_lab_procedures', 'num_procedures', 'num_medications',
    'number_outpatient', 'number_emergency', 'number_inpatient', 'number_diagnoses',
]
CATEGORICAL_IDS = ['admission_type_id', 'discharge_disposition_id', 'admission_source_id']
CATEGORICAL_TEXT = ['race', 'gender', 'payer_code', 'medical_specialty']
DIAG_COLS = ['diag_1', 'diag_2', 'diag_3']
ICD9_CHAPTERS = [
    (1, 140, 'infectious'), (140, 240, 'neoplasm'), (280, 290, 'blood'),
    (290, 320, 'mental'), (320, 390, 'nervous'), (390, 460, 'circulatory'),
    (460, 520, 'respiratory'), (520, 580, 'digestive'), (580, 630, 'genitourinary'),
    (630, 680, 'pregnancy'), (680, 710, 'skin'), (710, 740, 'musculoskeletal'),
    (740, 760, 'congenital'), (760, 780, 'perinatal'), (780, 800, 'symptoms_signs'),
    (800, 1000, 'injury_poisoning'),
]


def age_midpoint(text):
    """'[70-80)' -> 75.0; blank or unknown -> NaN."""
    s = str(text).strip().strip('[)(')
    try:
        lo, hi = s.split('-')
        return (float(lo) + float(hi)) / 2.0
    except ValueError:
        return np.nan


def weight_midpoint(text):
    """'[75-100)' -> 87.5; '>200' -> 200; blank -> NaN."""
    s = str(text).strip()
    if s == '':
        return np.nan
    if s.startswith('>'):
        try:
            return float(s[1:])
        except ValueError:
            return np.nan
    s = s.strip('[)(')
    try:
        lo, hi = s.split('-')
        return (float(lo) + float(hi)) / 2.0
    except ValueError:
        return np.nan


def diag_group(code):
    """ICD-9 code (e.g. '250.83', '428', 'V45', 'E900') -> body-system group."""
    s = str(code).strip()
    if s == '':
        return 'missing'
    if s[0] in 'Vv':
        return 'supplementary_V'
    if s[0] in 'Ee':
        return 'external_E'
    try:
        v = float(s)
    except ValueError:
        return 'other'
    if 250 <= v < 251:
        return 'diabetes_250'
    if 240 <= v < 280:
        return 'endocrine_other'
    for lo, hi, name in ICD9_CHAPTERS:
        if lo <= v < hi:
            return name
    return 'other'


def id_text(series):
    """Numeric code column -> text such as '1' (blank stays blank)."""
    num = pd.to_numeric(series, errors='coerce')
    out = pd.Series('', index=series.index, dtype=object)
    ok = num.notna()
    out[ok] = num[ok].astype(int).astype(str)
    return out


def map_code(series, mapping):
    return series.map(lambda x: mapping.get(str(x).strip(), np.nan))


def build_features(df, feats):
    """Turn raw patient rows into the model's input table (one row per stay)."""
    df = df.copy()
    for col in df.columns:
        df[col] = df[col].fillna('').astype(str)
    X = pd.DataFrame(index=df.index)

    X['age'] = df['age'].map(age_midpoint)
    X['weight'] = df['weight'].map(weight_midpoint)
    for col in NUMERIC:
        X[col] = pd.to_numeric(df[col], errors='coerce')
    X['prior_visits_1yr'] = X['number_outpatient'] + X['number_emergency'] + X['number_inpatient']

    X['max_glu_serum'] = map_code(df['max_glu_serum'], GLU_CODE)
    X['A1Cresult'] = map_code(df['A1Cresult'], A1C_CODE)
    X['change_in_meds'] = df['change'].map({'Ch': 1.0, 'No': 0.0})
    X['on_diabetes_med'] = df['diabetesMed'].map({'Yes': 1.0, 'No': 0.0})

    drug_block = pd.DataFrame(index=df.index)
    for d in DRUGS:
        drug_block[d] = map_code(df[d], DRUG_CODE)
        X['drug_' + d] = drug_block[d]
    X['n_diabetes_drugs_on'] = (drug_block > 0).sum(axis=1).where(drug_block.notna().any(axis=1))
    X['n_diabetes_drugs_changed'] = drug_block.isin([2, 3]).sum(axis=1).where(drug_block.notna().any(axis=1))

    # Categories: one yes/no column per level seen in patients.csv.
    # Any other value (or a blank) is scored as all zeros for that column.
    cat_frames = {
        'admission_type_id': id_text(df['admission_type_id']),
        'discharge_disposition_id': id_text(df['discharge_disposition_id']),
        'admission_source_id': id_text(df['admission_source_id']),
    }
    for col in CATEGORICAL_TEXT:
        cat_frames[col] = df[col].str.strip()
    extra = {}
    for col, values in feats['categories'].items():
        for v in values:
            extra[f'{col}={v}'] = (cat_frames[col] == v).astype(float)

    diag_groups = {c: df[c].map(diag_group) for c in DIAG_COLS}
    for c in DIAG_COLS:
        for g in feats['diag_groups']:
            extra[f'{c}_group={g}'] = (diag_groups[c] == g).astype(float)
    X = pd.concat([X, pd.DataFrame(extra, index=df.index)], axis=1)

    # Put the columns in exactly the order the model was trained with.
    if feats.get('columns'):
        for col in feats['columns']:
            if col not in X.columns:
                X[col] = 0.0
        X = X[feats['columns']]
    return X.astype(float)


def main(argv):
    if len(argv) != 3:
        print('Usage: python3 predict.py new_patients.csv out.csv', file=sys.stderr)
        return 2
    import lightgbm as lgb

    with open(os.path.join(HERE, 'features.json')) as fh:
        feats = json.load(fh)
    booster = lgb.Booster(model_file=os.path.join(HERE, 'model.txt'))

    raw = pd.read_csv(argv[1], dtype=str, keep_default_na=False)
    X = build_features(raw, feats)
    prob = booster.predict(X.values, num_threads=1)
    prob = np.clip(np.asarray(prob, dtype=float), 0.0, 1.0)
    pd.DataFrame({'p_back_30d': prob}).to_csv(argv[2], index=False)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
