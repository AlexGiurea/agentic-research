"""Shared input preparation for train.py and predict.py."""
import numpy as np, pandas as pd

NUM = ('age long_term_conditions home_medicines earlier_stay_days pulse_d1 pulse_d3 breaths_d1 breaths_d3 '
       'upper_pressure_d3 fever_days_d1_d3 lactate_d3 egfr_d3 albumin_d3 haemoglobin_d3 crp_d3 troponin_d1 '
       'falls_last_year weight_kg nutrition_score').split()
LOG = ['lactate_d3', 'crp_d3', 'troponin_d1']
CAT = {'sex': ['F', 'M'], 'arrival': ['emergency', 'other hospital', 'planned'],
       'main_problem': ['advanced cancer', 'heart failure', 'kidney failure', 'liver failure',
                        'major bleeding', 'pneumonia', 'sepsis', 'stroke'],
       'lives': ['alone', 'care home', 'with others'], 'walks_unaided': ['no', 'yes'],
       'oxygen_d3': ['high flow', 'mask', 'nasal tube', 'none'], 'confused_d3': ['no', 'yes']}
EARLY = ['palliative_team', 'feeding_tube']

def features(d):
    """Raw patient rows -> numeric table. Unknown values stay NaN. Only day 1-3 information is used."""
    d = d.reset_index(drop=True)
    def col(c):
        if c not in d: return pd.Series(np.nan, index=d.index, dtype=object)
        return d[c]
    def text(c):
        return col(c).map(lambda v: v.strip().lower() if isinstance(v, str) else '')
    def date(c):
        return pd.to_datetime(col(c), errors='coerce', format='mixed')
    x = {}
    for c in NUM:
        x[c] = pd.to_numeric(col(c), errors='coerce').astype(float).replace([np.inf, -np.inf], np.nan)
    for c, values in CAT.items():
        s = text(c)
        known = s.isin([v.lower() for v in values])
        for v in values:
            x[f'{c}={v}'] = (s == v.lower()).astype(float).where(known)
    arrived = date('arrival_date')
    for c in EARLY:
        said, when = text(c), date(c + '_date')
        flag = pd.Series(np.nan, index=d.index)
        flag[said == 'no'] = 0.0
        dated = when.notna() & arrived.notna()
        flag[dated] = ((when - arrived).dt.days[dated] <= 2).astype(float)  # day 1 = arrival day
        x[c + '_by_d3'] = flag
    return pd.DataFrame(x)

def score(m, x):
    """Apply the saved model, one row at a time in effect (no statistics from the new file are used)."""
    z = np.full(len(x), m['intercept'])
    for f in m['features']:
        v = x[f['name']].to_numpy(float)
        if f['name'] in NUM:
            v = np.clip(v, f['min'], f['max'])
        if f['name'] in LOG:
            v = np.log1p(v)
        v = np.where(np.isnan(v), f['fill'], v)
        z = z + f['weight'] * (v - f['mean']) / f['scale']
    return 1 / (1 + np.exp(-z))
