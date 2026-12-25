"""Predict the chance that a patient is alive 6 months (182 days) after arrival.

Uses only what is known by day 3 (day-1 and day-3 readings, arrival details and
history before the stay). Columns that are only known later (where the patient
went, discharge/death dates, total bill, ward moves, palliative/feeding-tube
records, whole-stay totals and last-entry scores) are deliberately NOT used.

Usage:  python3 predict.py new_patients.csv out.csv
Output: one column p_alive_6m (between 0 and 1), one row per input row, same order.
"""
import os
import sys
import pickle

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.pkl")

NUM = ['age', 'long_term_conditions', 'home_medicines', 'earlier_stay_days',
       'pulse_d1', 'pulse_d3', 'breaths_d1', 'breaths_d3', 'upper_pressure_d3',
       'fever_days_d1_d3', 'lactate_d3', 'egfr_d3', 'albumin_d3', 'haemoglobin_d3',
       'crp_d3', 'troponin_d1', 'falls_last_year', 'weight_kg']
CAT = ['sex', 'arrival', 'main_problem', 'lives', 'walks_unaided',
       'oxygen_d3', 'confused_d3']
YESNO = ['walks_unaided', 'confused_d3']


def prepare(df):
    """Keep only the day-3-safe columns, one row per patient, no cross-patient steps."""
    out = pd.DataFrame(index=df.index)
    for c in NUM:
        out[c] = pd.to_numeric(df[c], errors='coerce') if c in df else np.nan
    for c in CAT:
        if c in df:
            s = df[c].astype('object').where(df[c].notna(), None)
            s = s.map(lambda v: v.strip().lower() if isinstance(v, str) else v)
            out[c] = s
        else:
            out[c] = None
    return out


def build_pipeline():
    num_pipe = make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler())
    cat_pipe = make_pipeline(SimpleImputer(strategy='constant', fill_value='missing'),
                             OneHotEncoder(handle_unknown='ignore'))
    ct = ColumnTransformer([('num', num_pipe, NUM), ('cat', cat_pipe, CAT)])
    return make_pipeline(ct, LogisticRegression(max_iter=3000, C=1.0))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 predict.py new_patients.csv out.csv")
    src, dst = sys.argv[1], sys.argv[2]
    raw = pd.read_csv(src, dtype=str, keep_default_na=True)
    X = prepare(raw)
    for c in NUM:
        X[c] = pd.to_numeric(X[c], errors='coerce')
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    p_dead = model.predict_proba(X)[:, 1]
    p_alive = np.clip(1.0 - p_dead, 0.0, 1.0)
    pd.DataFrame({'p_alive_6m': p_alive}).to_csv(dst, index=False)


if __name__ == '__main__':
    main()
