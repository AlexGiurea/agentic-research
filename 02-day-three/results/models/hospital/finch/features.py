"""Turns a table laid out like patients.csv into model inputs, using only what is known on day 3."""
import numpy as np
import pandas as pd

NUM = ['age', 'long_term_conditions', 'home_medicines', 'earlier_stay_days', 'pulse_d1', 'pulse_d3',
       'breaths_d1', 'breaths_d3', 'upper_pressure_d3', 'fever_days_d1_d3', 'lactate_d3', 'egfr_d3',
       'albumin_d3', 'haemoglobin_d3', 'crp_d3', 'troponin_d1', 'falls_last_year', 'weight_kg',
       'nutrition_score']
CATS = {'sex': ['F', 'M'],
        'arrival': ['emergency', 'other hospital', 'planned'],
        'main_problem': ['advanced cancer', 'heart failure', 'kidney failure', 'liver failure',
                         'major bleeding', 'pneumonia', 'sepsis', 'stroke'],
        'lives': ['alone', 'care home', 'with others'],
        'walks_unaided': ['no', 'yes'],
        'oxygen_d3': ['none', 'nasal tube', 'mask', 'high flow'],
        'confused_d3': ['no', 'yes']}
DAY3_FLAGS = ['palliative_team', 'feeding_tube']


def build(df):
    """One row in, one row out; no statistics are taken across patients."""
    def col(name):
        return df[name] if name in df.columns else pd.Series(np.nan, index=df.index, dtype=object)

    def text(name):
        return col(name).astype('string').str.strip().str.lower()

    out = {}
    for c in NUM:
        out[c] = pd.to_numeric(col(c), errors='coerce').astype(float)
    out['pulse_change'] = out['pulse_d3'] - out['pulse_d1']
    out['breaths_change'] = out['breaths_d3'] - out['breaths_d1']
    for c, levels in CATS.items():
        v = text(c)
        for level in levels:
            out[f'{c}={level}'] = (v == level.lower()).fillna(False).astype(float).where(v.notna(), np.nan)
    arrived = pd.to_datetime(col('arrival_date'), errors='coerce', format='mixed')
    for c in DAY3_FLAGS:
        # Counts only if it happened on day 1, 2 or 3. Later entries are ignored.
        flag = text(c)
        when = pd.to_datetime(col(c + '_date'), errors='coerce', format='mixed')
        offset = (when - arrived).dt.days
        value = pd.Series(np.nan, index=df.index)
        value[offset <= 2] = 1.0
        value[offset > 2] = 0.0
        value[(flag == 'no').fillna(False) & when.isna()] = 0.0
        out[c + '_by_d3'] = value
    return pd.DataFrame(out, index=df.index).astype(float)


def target(df):
    """1 = alive 182 days after arrival, 0 = died within 182 days, NaN = not followed long enough."""
    a = pd.to_datetime(df['arrival_date'])
    dead = (pd.to_datetime(df['death_date']) - a).dt.days
    seen = (pd.to_datetime(df['last_news_date']) - a).dt.days
    y = pd.Series(np.nan, index=df.index)
    y[(seen >= 182)] = 1.0
    y[dead <= 182] = 0.0
    y[dead > 182] = 1.0
    return y
