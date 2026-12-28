"""Predict the chance that a diabetic patient is back in hospital within 30 days.

Usage:  python3 predict.py new_patients.csv out.csv
Reads model.txt and vocab.json saved next to this file (created by train.py).
Each row is scored on its own; no information is shared between rows.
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
DRUG_CODE = {'No': 0, 'Steady': 1, 'Down': 2, 'Up': 3}

NUM_COLS = [
    'time_in_hospital', 'num_lab_procedures', 'num_procedures', 'num_medications',
    'number_outpatient', 'number_emergency', 'number_inpatient', 'number_diagnoses',
]
VOCAB_COLS = [
    'race', 'gender', 'admission_type_id', 'discharge_disposition_id',
    'admission_source_id', 'payer_code', 'medical_specialty', 'max_glu_serum',
    'A1Cresult', 'change', 'diabetesMed',
]
DIAG_COLS = ['diag_1', 'diag_2', 'diag_3']
ALL_INPUT_COLS = (['race', 'gender', 'age', 'weight', 'admission_type_id',
                   'discharge_disposition_id', 'admission_source_id',
                   'time_in_hospital', 'payer_code', 'medical_specialty',
                   'num_lab_procedures', 'num_procedures', 'num_medications',
                   'number_outpatient', 'number_emergency', 'number_inpatient']
                  + DIAG_COLS + ['number_diagnoses', 'max_glu_serum', 'A1Cresult']
                  + DRUGS + ['change', 'diabetesMed'])


def _age(s):
    s = str(s).strip()
    if s.startswith('[') and '-' in s:
        try:
            lo, hi = s.strip('[)').split('-')
            return (float(lo) + float(hi)) / 2.0
        except ValueError:
            return np.nan
    return np.nan


def _weight(s):
    s = str(s).strip()
    if s.startswith('[') and '-' in s:
        try:
            lo, hi = s.strip('[)').split('-')
            return (float(lo) + float(hi)) / 2.0
        except ValueError:
            return np.nan
    return np.nan


def _icd(s):
    """ICD-9 code -> number. V codes -> 1000+, E codes -> 2000+."""
    s = str(s).strip()
    if s in ('', '?', 'nan', 'None'):
        return np.nan
    try:
        return float(s)
    except ValueError:
        pass
    try:
        if s[0] in 'Vv':
            return 1000.0 + float(s[1:])
        if s[0] in 'Ee':
            return 2000.0 + float(s[1:])
    except ValueError:
        pass
    return np.nan


def _chapter(v):
    """Map a numeric ICD-9 code to a coarse disease group (0 = missing)."""
    if np.isnan(v):
        return 0
    if 1000 <= v < 2000:
        return 1
    if v >= 2000:
        return 2
    if 250 <= v < 251:
        return 19
    bounds = [(140, 3), (240, 4), (280, 5), (290, 6), (320, 7), (390, 8),
              (460, 9), (520, 10), (580, 11), (630, 12), (680, 13), (710, 14),
              (740, 15), (760, 16), (780, 17), (800, 18)]
    for upper, code in bounds:
        if v < upper:
            return code
    return 20


def load_csv(path):
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    raw.columns = [c.strip() for c in raw.columns]
    for c in ALL_INPUT_COLS:
        if c not in raw.columns:
            raw[c] = ''
    raw = raw[ALL_INPUT_COLS].apply(lambda col: col.astype(str).str.strip())
    return raw


def build_features(raw, vocab):
    """Turn raw text rows into a float feature matrix. Works row by row."""
    f = pd.DataFrame(index=raw.index)
    f['age'] = raw['age'].map(_age)
    f['weight'] = raw['weight'].map(_weight)
    for c in NUM_COLS:
        f[c] = pd.to_numeric(raw[c], errors='coerce')

    # Diagnoses: numeric code and coarse disease group
    for c in DIAG_COLS:
        v = raw[c].map(_icd)
        f[c + '_num'] = v
        f[c + '_grp'] = v.map(_chapter).astype(float)

    # Diabetes medications: 0 = no, 1 = steady, 2 = down, 3 = up
    drug_vals = pd.DataFrame(index=raw.index)
    for d in DRUGS:
        code = raw[d].map(DRUG_CODE)
        f['drug_' + d] = code
        drug_vals[d] = code
    f['drugs_prescribed'] = (drug_vals > 0).sum(axis=1)
    f['drugs_up'] = (drug_vals == 3).sum(axis=1)
    f['drugs_down'] = (drug_vals == 2).sum(axis=1)

    # Derived per-stay measures
    days = f['time_in_hospital'].clip(lower=1)
    f['meds_per_day'] = f['num_medications'] / days
    f['labs_per_day'] = f['num_lab_procedures'] / days
    f['prior_visits'] = f['number_outpatient'] + f['number_emergency'] + f['number_inpatient']
    dis = pd.to_numeric(raw['discharge_disposition_id'], errors='coerce')
    f['discharged_expired'] = dis.isin([11, 19, 20, 21]).astype(float)
    f['discharged_home'] = (dis == 1).astype(float)

    # Categorical columns: integer codes from the training vocabulary
    for c in VOCAB_COLS:
        mapping = {v: i for i, v in enumerate(vocab[c])}
        f[c] = raw[c].map(mapping).astype(float)

    return f


def categorical_features():
    return VOCAB_COLS + [c + '_grp' for c in DIAG_COLS]


def main(argv):
    if len(argv) != 3:
        print('usage: python3 predict.py new_patients.csv out.csv', file=sys.stderr)
        return 2
    import lightgbm as lgb

    with open(os.path.join(HERE, 'vocab.json')) as fh:
        vocab = json.load(fh)
    booster = lgb.Booster(model_file=os.path.join(HERE, 'model.txt'))

    raw = load_csv(argv[1])
    feats = build_features(raw, vocab)
    feats = feats[booster.feature_name()]
    proba = booster.predict(feats, num_threads=1)
    proba = np.clip(proba, 0.0, 1.0)
    pd.DataFrame({'p_back_30d': proba}).to_csv(argv[2], index=False, float_format='%.6f')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
