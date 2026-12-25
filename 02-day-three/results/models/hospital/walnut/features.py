"""Turns the raw spreadsheet into inputs known by the end of day 3 (used by train.py and predict.py)."""
import numpy as np
import pandas as pd

NUM = ['age', 'long_term_conditions', 'home_medicines', 'earlier_stay_days', 'pulse_d1', 'pulse_d3',
       'breaths_d1', 'breaths_d3', 'upper_pressure_d3', 'fever_days_d1_d3', 'lactate_d3', 'egfr_d3',
       'albumin_d3', 'haemoglobin_d3', 'crp_d3', 'troponin_d1', 'falls_last_year', 'weight_kg']
LOG = ['lactate_d3', 'crp_d3', 'troponin_d1', 'earlier_stay_days']
CATS = {'arrival': ['emergency', 'other hospital', 'planned'],
        'main_problem': ['pneumonia', 'advanced cancer', 'heart failure', 'kidney failure', 'liver failure',
                         'major bleeding', 'sepsis', 'stroke'],
        'lives': ['with others', 'alone', 'care home'],
        'oxygen_d3': ['none', 'nasal tube', 'mask', 'high flow']}
YES = ['walks_unaided', 'confused_d3']
EVENTS = {'palliative_by_d3': 'palliative_team_date', 'feeding_tube_by_d3': 'feeding_tube_date'}


def _text(d, c):
    if c not in d:
        return pd.Series(np.nan, index=d.index, dtype=object)
    s = d[c].astype(object)
    return s.where(s.isna(), s.astype(str).str.strip().str.lower())


def make_features(d):
    out = {}
    for c in NUM:
        v = pd.to_numeric(d[c], errors='coerce') if c in d else pd.Series(np.nan, index=d.index)
        v = v.astype(float).replace([np.inf, -np.inf], np.nan)
        out[c] = np.log1p(v.clip(lower=0)) if c in LOG else v
    out['female'] = _text(d, 'sex').map({'f': 1.0, 'm': 0.0}).astype(float)
    for c in YES:
        out[c] = _text(d, c).map({'yes': 1.0, 'no': 0.0}).astype(float)
    for c, levels in CATS.items():
        t = _text(d, c)
        for lv in levels[1:]:           # the first level is the reference; an empty or unknown entry stays unknown
            out[f'{c}={lv}'] = (t == lv).astype(float).where(t.isin(levels))
    # Day 1 is the arrival day, so day 3 is arrival + 2. Anything dated later is deliberately ignored.
    day0 = pd.to_datetime(d['arrival_date'], errors='coerce') if 'arrival_date' in d else pd.Series(pd.NaT, index=d.index)
    for name, c in EVENTS.items():
        when = pd.to_datetime(d[c], errors='coerce') if c in d else pd.Series(pd.NaT, index=d.index)
        out[name] = ((when - day0).dt.days <= 2).astype(float).where(day0.notna())
    return pd.DataFrame(out, index=d.index)
