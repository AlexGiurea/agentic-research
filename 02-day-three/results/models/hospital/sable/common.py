"""Feature preparation: only information available by the end of day 3."""
import numpy as np
import pandas as pd

NUM = ['age', 'long_term_conditions', 'home_medicines', 'earlier_stay_days',
       'pulse_d1', 'pulse_d3', 'breaths_d1', 'breaths_d3', 'upper_pressure_d3',
       'fever_days_d1_d3', 'lactate_d3', 'egfr_d3', 'albumin_d3', 'haemoglobin_d3',
       'crp_d3', 'troponin_d1', 'falls_last_year', 'weight_kg', 'nutrition_score']
CAT = {'sex': ['F', 'M'],
       'arrival': ['emergency', 'other hospital', 'planned'],
       'main_problem': ['advanced cancer', 'heart failure', 'kidney failure', 'liver failure',
                        'major bleeding', 'pneumonia', 'sepsis', 'stroke'],
       'lives': ['alone', 'care home', 'with others'],
       'walks_unaided': ['no', 'yes'],
       'oxygen_d3': ['none', 'nasal tube', 'mask', 'high flow'],
       'confused_d3': ['no', 'yes']}
EARLY = ['palliative_team', 'feeding_tube']


def _column(df, name):
    return df[name] if name in df.columns else pd.Series(np.nan, index=df.index, dtype=object)


def _text(df, name):
    return _column(df, name).astype('string').str.strip().str.lower()


def features(df):
    out = {}
    for c in NUM:
        out[c] = pd.to_numeric(_column(df, c), errors='coerce').astype(float)
    for c in ['crp_d3', 'troponin_d1', 'lactate_d3']:
        out[c] = np.log1p(out[c].clip(lower=0))
    out['pulse_change'] = out['pulse_d3'] - out['pulse_d1']
    out['breaths_change'] = out['breaths_d3'] - out['breaths_d1']
    for c, values in CAT.items():
        s = _text(df, c)
        for v in values:
            x = (s == v.lower()).astype('float').astype(float)
            out[f'{c}={v}'] = x.where(s.notna(), np.nan).astype(float)
    arrived = pd.to_datetime(_column(df, 'arrival_date'), errors='coerce', format='mixed')
    for c in EARLY:
        when = pd.to_datetime(_column(df, c + '_date'), errors='coerce', format='mixed')
        day = (when - arrived).dt.days          # 0 = day 1
        flag = _text(df, c)
        x = pd.Series(np.nan, index=df.index, dtype=float)
        x[(flag == 'no').fillna(False)] = 0.0
        x[day > 2] = 0.0                        # happened after day 3: not yet known
        x[day <= 2] = 1.0
        out[c + '_by_day3'] = x
    return pd.DataFrame(out, index=df.index).astype(float)
