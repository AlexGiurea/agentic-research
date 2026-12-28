"""Turn a raw patient table into the facts known by the end of day 3."""
import numpy as np
import pandas as pd

NUM = ['age', 'long_term_conditions', 'home_medicines', 'earlier_stay_days', 'pulse_d1', 'pulse_d3',
       'breaths_d1', 'breaths_d3', 'upper_pressure_d3', 'fever_days_d1_d3', 'lactate_d3', 'egfr_d3',
       'albumin_d3', 'haemoglobin_d3', 'crp_d3', 'troponin_d1', 'falls_last_year', 'weight_kg']
CAT = {'sex': ['F', 'M'], 'arrival': ['emergency', 'other hospital', 'planned'],
       'main_problem': ['advanced cancer', 'heart failure', 'kidney failure', 'liver failure',
                        'major bleeding', 'pneumonia', 'sepsis', 'stroke'],
       'lives': ['alone', 'care home', 'with others'], 'walks_unaided': ['no', 'yes'],
       'oxygen_d3': ['none', 'nasal tube', 'mask', 'high flow'], 'confused_d3': ['no', 'yes']}
# Share of 'yes' patients whose event had happened by day 3, used when the date is unusable.
YES_NO_DATE = {'palliative_team': 0.32, 'feeding_tube': 0.42}
SKEWED = ['lactate_d3', 'crp_d3', 'troponin_d1', 'earlier_stay_days']


def _text(df, c):
    if c not in df:
        return pd.Series(np.nan, index=df.index, dtype=object)
    s = df[c].astype(object)
    return s.where(s.isna(), s.astype(str).str.strip().str.lower())


def _date(df, c):
    return pd.to_datetime(_text(df, c), errors='coerce', format='%Y-%m-%d')


def make_features(df):
    out = {}
    for c in NUM:
        s = pd.to_numeric(df[c], errors='coerce') if c in df else pd.Series(np.nan, index=df.index)
        s = s.astype(float).replace([np.inf, -np.inf], np.nan)
        out[c] = np.log1p(s.clip(lower=0)) if c in SKEWED else s
    for c, levels in CAT.items():
        s = _text(df, c)
        known = s.isin([v.lower() for v in levels])
        for v in levels:
            out[f'{c}={v}'] = (s == v.lower()).astype(float).where(known)
    # Events during the stay count only if they had happened by day 3 (arrival + 2 days).
    arrived = _date(df, 'arrival_date')
    for c, share in YES_NO_DATE.items():
        answer = _text(df, c)
        day = (_date(df, c + '_date') - arrived).dt.days
        flag = (day <= 2).astype(float).where(day.notna())
        flag = flag.mask(day.isna() & (answer == 'no'), 0.0)
        out[c + '_by_d3'] = flag.mask(day.isna() & (answer == 'yes'), share)
    return pd.DataFrame(out, index=df.index)
