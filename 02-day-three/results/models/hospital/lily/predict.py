"""Chance of being alive six months (182 days) after arrival, judged at the end of day 3.
Usage: python3 predict.py new_patients.csv out.csv     (needs model.json next to this file)

Only things known by the end of day 3 are used. Columns filled in later in the
stay (where the patient went, cost, dates of leaving or death, ...) are ignored.
"""
import json, os, sys
import numpy as np
import pandas as pd

NUM = ['age', 'long_term_conditions', 'home_medicines', 'earlier_stay_days', 'pulse_d1', 'pulse_d3',
       'breaths_d1', 'breaths_d3', 'upper_pressure_d3', 'fever_days_d1_d3', 'lactate_d3', 'egfr_d3',
       'albumin_d3', 'haemoglobin_d3', 'crp_d3', 'troponin_d1', 'falls_last_year', 'weight_kg']
LOG = {'lactate_d3', 'crp_d3', 'troponin_d1'}
CAT = {'sex': ['F', 'M'],
       'arrival': ['emergency', 'other hospital', 'planned'],
       'main_problem': ['advanced cancer', 'heart failure', 'kidney failure', 'liver failure',
                        'major bleeding', 'pneumonia', 'sepsis', 'stroke'],
       'lives': ['alone', 'care home', 'with others'],
       'walks_unaided': ['no', 'yes'],
       'oxygen_d3': ['none', 'nasal tube', 'mask', 'high flow'],
       'confused_d3': ['no', 'yes']}


def text(df, c):
    if c not in df:
        return pd.Series(np.nan, index=df.index, dtype=object)
    s = df[c].astype(object)
    return s.where(s.isna(), s.astype(str).str.strip().str.lower())


def by_day3(df, flag):
    """1 = started by day 3, 0 = not started by day 3, blank = cannot tell."""
    a = pd.to_datetime(text(df, 'arrival_date'), errors='coerce', format='%Y-%m-%d')
    d = pd.to_datetime(text(df, flag + '_date'), errors='coerce', format='%Y-%m-%d')
    out = pd.Series(np.nan, index=df.index)
    out[text(df, flag) == 'no'] = 0.0
    gap = (d - a).dt.days
    out[gap.notna()] = (gap[gap.notna()] <= 2).astype(float)
    return out


def features(df):
    x = {}
    for c in NUM:
        v = pd.to_numeric(df[c], errors='coerce') if c in df else pd.Series(np.nan, index=df.index)
        v = v.astype(float).replace([np.inf, -np.inf], np.nan)
        x[c] = np.log1p(v.clip(lower=0)) if c in LOG else v
    for c, vals in CAT.items():
        s = text(df, c)
        known = s.isin([v.lower() for v in vals])
        for v in vals[1:]:
            x[c + '=' + v] = (s == v.lower()).astype(float).where(known)
    x['palliative_by_day3'] = by_day3(df, 'palliative_team')
    x['feeding_tube_by_day3'] = by_day3(df, 'feeding_tube')
    return pd.DataFrame(x)


def fill(Z, cov):
    """Fill each patient's blanks with the best guess from their own known values."""
    Z = Z.copy()
    for i in np.where(np.isnan(Z).any(axis=1))[0]:
        m = np.isnan(Z[i])
        o = ~m
        Z[i, m] = cov[np.ix_(m, o)] @ np.linalg.solve(cov[np.ix_(o, o)], Z[i, o]) if o.any() else 0.0
    return Z


def predict(df, model):
    x = features(df)[model['columns']].to_numpy(float)
    x = np.clip(x, model['low'], model['high'])
    Z = fill((x - np.array(model['mean'])) / np.array(model['sd']), np.array(model['cov']))
    s = model['intercept'] + Z @ np.array(model['coef'])
    return 1 / (1 + np.exp(-s))


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('Usage: python3 predict.py new_patients.csv out.csv')
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, 'model.json')) as f:
        model = json.load(f)
    data = pd.read_csv(sys.argv[1])
    pd.DataFrame({'p_alive_6m': predict(data, model)}).to_csv(sys.argv[2], index=False)
