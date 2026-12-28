"""Readmission risk for diabetes hospital stays.

Usage:  python3 predict.py new_patients.csv out.csv

Reads a file in the same layout as patients.csv (any cell may be empty) and writes
out.csv with one column, p_back_30d: the estimated chance (0 to 1) that the patient
is back in hospital within 30 days of discharge, one row per stay, same order.

Uses only the information known on the day of discharge. The columns encounter_id,
patient_nbr and readmitted are ignored. Stays where the patient died in hospital
(discharge codes 11, 19, 20, 21) get 0, because the model was trained on patients
who left alive and no one in the training data who died was readmitted.
"""
import os
import sys
import json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(HERE, 'model.txt')
CATS_FILE = os.path.join(HERE, 'categories.json')
EXPIRED_CODES = {'11', '19', '20', '21'}

DRUGS = ['metformin', 'repaglinide', 'nateglinide', 'chlorpropamide', 'glimepiride', 'acetohexamide',
         'glipizide', 'glyburide', 'tolbutamide', 'pioglitazone', 'rosiglitazone', 'acarbose', 'miglitol',
         'troglitazone', 'tolazamide', 'examide', 'citoglipton', 'insulin', 'glyburide-metformin',
         'glipizide-metformin', 'glimepiride-pioglitazone', 'metformin-rosiglitazone', 'metformin-pioglitazone']
NUM = ['time_in_hospital', 'num_lab_procedures', 'num_procedures', 'num_medications', 'number_outpatient',
       'number_emergency', 'number_inpatient', 'number_diagnoses']
ID_CATS = ['admission_type_id', 'discharge_disposition_id', 'admission_source_id']
OTHER_CATS = ['race', 'gender', 'max_glu_serum', 'A1Cresult', 'medical_specialty', 'payer_code']


def icd_group(code):
    """Groups an ICD-9 code (first three digits, e.g. 250.83 or V45) into a broad disease group."""
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return 'missing'
    s = str(code).strip()
    if s == '':
        return 'missing'
    if s[0] == 'V':
        return 'V_supplementary'
    if s[0] == 'E':
        return 'E_external'
    try:
        v = float(s)
    except ValueError:
        return 'other'
    if 250 <= v < 251:
        return 'diabetes'
    if 390 <= v < 460 or 785 <= v < 786:
        return 'circulatory'
    if 460 <= v < 520 or 786 <= v < 787:
        return 'respiratory'
    if 520 <= v < 580 or 787 <= v < 788:
        return 'digestive'
    if 580 <= v < 630 or 788 <= v < 789:
        return 'genitourinary'
    if 240 <= v < 280:
        return 'endocrine_other'
    if 710 <= v < 740:
        return 'musculoskeletal'
    if 140 <= v < 240:
        return 'neoplasm'
    if 800 <= v < 1000:
        return 'injury'
    if 290 <= v < 320:
        return 'mental'
    if 1 <= v < 140:
        return 'infectious'
    if 680 <= v < 710 or 782 <= v < 783:
        return 'skin'
    return 'other_icd'


def _clean_code(series):
    """Turns codes such as '11', '11.0' or blank into a plain string, blank becomes 'missing'."""
    s = series.astype(str).str.strip()
    s = s.str.replace(r'\.0$', '', regex=True)
    return s.where(~s.isin(['', 'nan', 'None', '<NA>']), 'missing')


def build_features(raw):
    """raw: DataFrame in the patients.csv layout (text, empty cells allowed). Returns the model features."""
    d = raw.copy()
    for c in d.columns:
        d[c] = d[c].astype(str).str.strip().replace({'': np.nan, 'nan': np.nan})
    X = pd.DataFrame(index=d.index)
    for c in NUM:
        X[c] = pd.to_numeric(d[c], errors='coerce')
    age = d['age'].astype(str).str.extract(r'\[(\d+)-(\d+)\)').astype(float)
    X['age_mid'] = (age[0] + age[1]) / 2
    w = d['weight'].astype(str).str.extract(r'\[(\d+)-(\d+)\)').astype(float)
    X['weight_lb'] = w.mean(axis=1)
    X['prior_visits'] = X[['number_outpatient', 'number_emergency', 'number_inpatient']].sum(axis=1, min_count=1)
    drug = pd.DataFrame({c: d[c].fillna('No').astype(str) for c in DRUGS}, index=d.index)
    X['n_drugs_on'] = (drug != 'No').sum(axis=1)
    X['n_drugs_up'] = (drug == 'Up').sum(axis=1)
    X['n_drugs_down'] = (drug == 'Down').sum(axis=1)
    X['n_drugs_steady'] = (drug == 'Steady').sum(axis=1)
    X['insulin_on'] = (drug['insulin'] != 'No').astype(int)
    X['med_change'] = (d['change'].astype(str) == 'Ch').astype(int)
    X['diabetes_med'] = (d['diabetesMed'].astype(str) == 'Yes').astype(int)
    for c in ['diag_1', 'diag_2', 'diag_3']:
        X[c + '_grp'] = d[c].map(icd_group).astype(str)
    X['diag_1_raw3'] = _clean_code(d['diag_1'].astype(str).str.slice(0, 3))
    for c in OTHER_CATS + ID_CATS:
        X[c] = d[c].astype(str).replace({'nan': np.nan})
    for c in ID_CATS:
        X[c] = _clean_code(X[c])
    for c in OTHER_CATS:
        X[c] = X[c].fillna('missing')
    for c in ['metformin', 'insulin', 'glipizide', 'glyburide', 'pioglitazone']:
        X[c] = drug[c]
    for c in X.columns:
        if c not in NUM and c not in ('age_mid', 'weight_lb', 'prior_visits') and not c.startswith('n_') \
                and c not in ('insulin_on', 'med_change', 'diabetes_med'):
            X[c] = X[c].astype(object).where(X[c].notna(), 'missing').astype(str)
    return X


def _expired_mask(raw):
    code = _clean_code(raw['discharge_disposition_id'].astype(str))
    return code.isin(EXPIRED_CODES).values


def main(argv):
    import lightgbm as lgb
    if len(argv) != 3:
        print('Usage: python3 predict.py new_patients.csv out.csv', file=sys.stderr)
        return 2
    in_path, out_path = argv[1], argv[2]
    raw = pd.read_csv(in_path, dtype=str, keep_default_na=False)
    X = build_features(raw)
    with open(CATS_FILE) as f:
        cats = json.load(f)
    for c, levels in cats.items():
        s = X[c].astype(str)
        X[c] = pd.Categorical(s.where(s.isin(levels), np.nan), categories=levels)
    booster = lgb.Booster(model_file=MODEL_FILE)
    X = X[booster.feature_name()]
    p = booster.predict(X, num_threads=1)
    p = np.clip(p, 0.0, 1.0)
    p[_expired_mask(raw)] = 0.0
    pd.DataFrame({'p_back_30d': p}).to_csv(out_path, index=False)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
