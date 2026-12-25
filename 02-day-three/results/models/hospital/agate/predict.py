"""Chance of being alive 182 days after arrival, using only what is known by day 3.

Usage:  python3 predict.py new_patients.csv out.csv
Needs model.json in the same folder. Each patient is handled on their own.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

NUM = ['age', 'long_term_conditions', 'home_medicines', 'earlier_stay_days', 'pulse_d1', 'pulse_d3',
       'breaths_d1', 'breaths_d3', 'upper_pressure_d3', 'fever_days_d1_d3', 'lactate_d3', 'egfr_d3',
       'albumin_d3', 'haemoglobin_d3', 'crp_d3', 'troponin_d1', 'falls_last_year', 'weight_kg']
LOG = {'crp_d3', 'troponin_d1', 'lactate_d3', 'earlier_stay_days'}   # skewed: use log(1 + x)
# first level listed is the reference level
CAT = {'sex': ['F', 'M'],
       'arrival': ['emergency', 'other hospital', 'planned'],
       'main_problem': ['pneumonia', 'advanced cancer', 'heart failure', 'kidney failure',
                        'liver failure', 'major bleeding', 'sepsis', 'stroke'],
       'lives': ['with others', 'alone', 'care home'],
       'walks_unaided': ['yes', 'no'],
       'oxygen_d3': ['none', 'nasal tube', 'mask', 'high flow'],
       'confused_d3': ['no', 'yes']}
# Whole-stay yes/no columns: count only if they had happened by day 3 (arrival date + 2 days).
# The number is the share of all "yes" patients whose date was by day 3; used if the date is unusable.
EVENTS = {'palliative_team': 0.323, 'feeding_tube': 0.420}
FEATURES = NUM + [f'{c}={v}' for c, vs in CAT.items() for v in vs[1:]] + [f'{e}_by_d3' for e in EVENTS]


def text(df, c):
    if c not in df:
        return pd.Series([None] * len(df), index=df.index, dtype=object)
    return df[c].astype(object).map(lambda v: None if pd.isna(v) else str(v).strip().lower())


def dates(df, c):
    return pd.to_datetime(text(df, c), errors='coerce', format='%Y-%m-%d')


def encode(df, limits):
    """Table -> number matrix; NaN = not known."""
    out = []
    for c in NUM:
        x = pd.to_numeric(text(df, c), errors='coerce').to_numpy(float)
        x = np.clip(x, *limits[c])
        out.append(np.log1p(x) if c in LOG else x)
    for c, vs in CAT.items():
        t = text(df, c)
        ok = t.isin([v.lower() for v in vs]).to_numpy()
        for v in vs[1:]:
            out.append(np.where(ok, (t == v.lower()).to_numpy(float), np.nan))
    for e, share in EVENTS.items():
        t = text(df, e)
        day = (dates(df, e + '_date') - dates(df, 'arrival_date')).dt.days.to_numpy(float)
        x = np.full(len(df), np.nan)
        x[(t == 'yes').to_numpy()] = share
        has = ~np.isnan(day)
        x[has] = (day[has] <= 2).astype(float)
        x[(t == 'no').to_numpy()] = 0.0
        out.append(x)
    return np.column_stack(out)


def fill(X, mean, cov):
    """Replace unknown values by their best estimate given that same patient's known values."""
    X = X.copy()
    for i in np.flatnonzero(np.isnan(X).any(axis=1)):
        m = np.isnan(X[i])
        k = ~m
        X[i, m] = mean[m]
        if k.any():
            X[i, m] += cov[np.ix_(m, k)] @ np.linalg.solve(cov[np.ix_(k, k)], X[i, k] - mean[k])
    return X


def predict(df, M):
    X = fill(encode(df, M['limits']), np.array(M['mean']), np.array(M['cov']))
    return 1 / (1 + np.exp(-(M['intercept'] + X @ np.array(M['coef']))))


def main():
    if len(sys.argv) != 3:
        sys.exit('Usage: python3 predict.py new_patients.csv out.csv')
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, 'model.json')) as f:
        M = json.load(f)
    df = pd.read_csv(sys.argv[1], dtype=str, encoding='utf-8-sig', skip_blank_lines=False)
    pd.DataFrame({'p_alive_6m': predict(df, M)}).to_csv(sys.argv[2], index=False)


if __name__ == '__main__':
    main()
