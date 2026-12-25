"""Turns the raw spreadsheet into model inputs, using only what is known by day 3."""
import numpy as np
import pandas as pd

NUM = ['age', 'long_term_conditions', 'home_medicines', 'earlier_stay_days', 'pulse_d1', 'pulse_d3',
       'breaths_d1', 'breaths_d3', 'upper_pressure_d3', 'fever_days_d1_d3', 'lactate_d3', 'egfr_d3',
       'albumin_d3', 'haemoglobin_d3', 'crp_d3', 'troponin_d1', 'falls_last_year', 'weight_kg']
LOG = ['lactate_d3', 'crp_d3', 'troponin_d1']
YESNO = {'walks_unaided': ('yes', 'no'), 'confused_d3': ('yes', 'no'), 'sex': ('M', 'F')}
CATS = {'main_problem': ['advanced cancer', 'heart failure', 'kidney failure', 'liver failure',
                         'major bleeding', 'pneumonia', 'sepsis', 'stroke'],
        'lives': ['alone', 'care home', 'with others'],
        'arrival': ['emergency', 'other hospital', 'planned'],
        'oxygen_d3': ['none', 'nasal tube', 'mask', 'high flow']}
# Day 1 = arrival day, so day 3 = arrival + 2 days. Later events are not known yet and are ignored.
EVENTS = ['palliative_team_date', 'feeding_tube_date']


def make_features(raw):
    def col(c):
        return raw[c] if c in raw.columns else pd.Series(np.nan, index=raw.index, dtype=object)

    def text(c):
        return col(c).astype('object').where(col(c).notna(), '').astype(str).str.strip().str.lower()

    X = pd.DataFrame(index=raw.index)
    for c in NUM:
        v = pd.to_numeric(col(c), errors='coerce').astype(float)
        X[c] = np.log1p(v.clip(lower=0)) if c in LOG else v
    for c, (one, zero) in YESNO.items():
        X[c] = text(c).map({one.lower(): 1.0, zero.lower(): 0.0}).astype(float)
    for c, levels in CATS.items():
        t = text(c)
        for lv in levels:
            X[c + '=' + lv] = (t == lv).astype(float).where(t.isin(levels))
    arr = pd.to_datetime(col('arrival_date'), errors='coerce', format='%Y-%m-%d')
    for c in EVENTS:
        day = (pd.to_datetime(col(c), errors='coerce', format='%Y-%m-%d') - arr).dt.days
        X[c.replace('_date', '_by_day3')] = ((day >= 0) & (day <= 2)).astype(float).where(arr.notna())
    return X
