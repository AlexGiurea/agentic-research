"""Turns raw patient rows into model inputs, using only what is known by day 3."""
import numpy as np
import pandas as pd

NUMERIC = ['age', 'long_term_conditions', 'home_medicines', 'earlier_stay_days', 'pulse_d1', 'pulse_d3',
           'breaths_d1', 'breaths_d3', 'upper_pressure_d3', 'fever_days_d1_d3', 'lactate_d3', 'egfr_d3',
           'albumin_d3', 'haemoglobin_d3', 'crp_d3', 'troponin_d1', 'falls_last_year', 'weight_kg',
           'nutrition_score']
CATEGORIES = {
    'sex': ['F', 'M'],
    'arrival': ['emergency', 'other hospital', 'planned'],
    'main_problem': ['advanced cancer', 'heart failure', 'kidney failure', 'liver failure', 'major bleeding',
                     'pneumonia', 'sepsis', 'stroke'],
    'lives': ['alone', 'care home', 'with others'],
    'walks_unaided': ['no', 'yes'],
    'oxygen_d3': ['none', 'nasal tube', 'mask', 'high flow'],
    'confused_d3': ['no', 'yes'],
}
DATED = ['palliative_team', 'feeding_tube']  # count only if dated day 1, 2 or 3
LOGGED = ['lactate_d3', 'crp_d3', 'troponin_d1', 'earlier_stay_days']


def build(raw):
    n = len(raw)

    def col(name):
        return raw[name] if name in raw else pd.Series([np.nan] * n, index=raw.index)

    out = {}
    for c in NUMERIC:
        v = pd.to_numeric(col(c), errors='coerce').astype(float)
        out[c] = np.log1p(v.clip(lower=0)) if c in LOGGED else v
    for c, levels in CATEGORIES.items():
        v = col(c).astype('string').str.strip()
        v = v.str.upper() if c == 'sex' else v.str.lower()
        known = v.isin(levels).fillna(False).to_numpy(bool)
        for level in levels:
            hit = (v == level).fillna(False).to_numpy(bool)
            out[f'{c}={level}'] = np.where(known, hit.astype(float), np.nan)
    arrived = pd.to_datetime(col('arrival_date'), errors='coerce', format='mixed')
    for c in DATED:
        flag = col(c).astype('string').str.strip().str.lower()
        when = pd.to_datetime(col(c + '_date'), errors='coerce', format='mixed')
        day = (when - arrived).dt.days + 1
        v = np.full(n, np.nan)
        v[(flag == 'no').fillna(False).to_numpy(bool)] = 0
        v[(day > 3).to_numpy(bool)] = 0
        v[(day <= 3).to_numpy(bool)] = 1
        out[c + '_by_d3'] = v
    return pd.DataFrame(out, index=raw.index)
