#!/usr/bin/env python3
"""Predict the chance that a patient is alive 6 months (182 days) after arrival.

Usage: python3 predict.py new_patients.csv out.csv

Uses only the admission and day-1/day-3 information in each row (see report.md).
Each row is scored on its own, using the coefficients saved in model.json.
"""
import sys
import json
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, 'model.json')

NUM_COLS = ['age', 'long_term_conditions', 'home_medicines', 'earlier_stay_days', 'pulse_d1', 'pulse_d3',
            'breaths_d1', 'breaths_d3', 'upper_pressure_d3', 'fever_days_d1_d3', 'lactate_d3', 'egfr_d3',
            'albumin_d3', 'haemoglobin_d3', 'crp_d3', 'troponin_d1', 'falls_last_year', 'weight_kg',
            'nutrition_score']
LOG_COLS = ['crp_d3', 'troponin_d1', 'lactate_d3', 'home_medicines', 'earlier_stay_days',
            'long_term_conditions', 'falls_last_year']
MAIN_PROBLEMS = ['advanced cancer', 'heart failure', 'kidney failure', 'liver failure', 'major bleeding',
                 'pneumonia', 'sepsis', 'stroke']
LIVES = ['alone', 'care home', 'with others']
OXYGEN = ['high flow', 'mask', 'nasal tube', 'none']


def _txt(df, col):
    if col not in df.columns:
        return pd.Series([''] * len(df), index=df.index)
    return df[col].fillna('').astype(str).str.strip().str.lower()


def features(df):
    """Turn raw patient rows (strings or numbers, any cell may be empty) into a numeric matrix."""
    out = pd.DataFrame(index=df.index)
    for c in NUM_COLS:
        if c in df.columns:
            out[c] = pd.to_numeric(df[c].replace('', np.nan), errors='coerce')
        else:
            out[c] = np.nan
    for c in LOG_COLS:
        out[c] = np.log1p(out[c].clip(lower=0))
    sex = _txt(df, 'sex')
    out['sex'] = sex.map({'f': 0.0, 'm': 1.0})
    arrival = _txt(df, 'arrival')
    out['arrival_emergency'] = (arrival == 'emergency').astype(int)
    out['arrival_other'] = (arrival == 'other hospital').astype(int)
    out['arrival_planned'] = (arrival == 'planned').astype(int)
    mp = _txt(df, 'main_problem')
    for p in MAIN_PROBLEMS:
        out['mp_' + p.replace(' ', '_')] = (mp == p).astype(int)
    lives = _txt(df, 'lives')
    for l in LIVES:
        out['lives_' + l.replace(' ', '_')] = (lives == l).astype(int)
    out['lives_missing'] = (lives == '').astype(int)
    out['walks_unaided'] = _txt(df, 'walks_unaided').map({'yes': 1.0, 'no': 0.0})
    out['confused_d3'] = _txt(df, 'confused_d3').map({'yes': 1.0, 'no': 0.0})
    o2 = _txt(df, 'oxygen_d3')
    for o in OXYGEN:
        out['o2_' + o.replace(' ', '_')] = (o2 == o).astype(int)
    return out


def apply_model(X, m):
    X = X.reindex(columns=m['columns']).astype(float)
    # "was missing" flags are taken before filling; every column is then filled with its training median
    flags = {c + '__missing': X[c].isna().astype(float) for c in m['missing_flag_cols']}
    for c, med in m['medians'].items():
        X[c] = X[c].fillna(med)
    X = X.fillna(0.0)
    for name, vals in flags.items():
        X[name] = vals
    X = X.reindex(columns=m['final_columns'], fill_value=0.0)
    z = (X.values - np.array(m['scaler_mean'])) / np.array(m['scaler_scale'])
    logit = z @ np.array(m['coef']) + m['intercept']
    return 1.0 / (1.0 + np.exp(-logit))


def main():
    if len(sys.argv) != 3:
        sys.exit('usage: python3 predict.py new_patients.csv out.csv')
    src, dst = sys.argv[1], sys.argv[2]
    with open(MODEL_PATH) as fh:
        model = json.load(fh)
    raw = pd.read_csv(src, dtype=str, keep_default_na=False)
    X = features(raw)
    p = apply_model(X, model)
    p = np.clip(p, 0.0, 1.0)
    pd.DataFrame({'p_alive_6m': p}).to_csv(dst, index=False)
    print(f'wrote {len(p)} predictions to {dst}')


if __name__ == '__main__':
    main()
