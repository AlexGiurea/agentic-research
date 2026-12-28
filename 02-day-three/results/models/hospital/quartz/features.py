"""Feature building shared by train.py and predict.py. Row-wise only."""
import numpy as np, pandas as pd

NUM = ['age','long_term_conditions','home_medicines','earlier_stay_days','pulse_d1','pulse_d3','breaths_d1',
       'breaths_d3','upper_pressure_d3','fever_days_d1_d3','lactate_d3','egfr_d3','albumin_d3','haemoglobin_d3',
       'crp_d3','troponin_d1','falls_last_year','weight_kg','nutrition_score']
CATS = {'sex':['F','M'], 'arrival':['emergency','other hospital','planned'],
        'main_problem':['advanced cancer','heart failure','kidney failure','liver failure','major bleeding','pneumonia','sepsis','stroke'],
        'lives':['alone','care home','with others'], 'oxygen_d3':['none','nasal tube','mask','high flow']}
YESNO = ['walks_unaided','confused_d3','palliative_team','feeding_tube']
# death_date and last_news_date are the outcome and are never read here.

def build(df):
    X = {}
    text = lambda c: df[c].astype('string').str.strip().str.lower() if c in df else pd.Series(pd.NA, index=df.index, dtype='string')
    num = lambda c: pd.to_numeric(df[c], errors='coerce').astype(float) if c in df else pd.Series(np.nan, index=df.index)
    for c in NUM:
        X[c] = num(c)
    for c in ['lactate_d3','crp_d3','troponin_d1']:
        X[c] = np.log1p(X[c].clip(lower=0))
    for c in YESNO:
        X[c] = text(c).map({'yes':1.0,'no':0.0}).astype(float)
    for c, levels in CATS.items():
        v = text(c)
        for lv in levels:
            X[f'{c}={lv}'] = (v == lv.lower()).fillna(False).astype(float).where(v.notna(), np.nan)
    X['pulse_change'] = X['pulse_d3'] - X['pulse_d1']
    X['breaths_change'] = X['breaths_d3'] - X['breaths_d1']
    return pd.DataFrame(X, index=df.index)

def target(df):
    days = (pd.to_datetime(df.death_date) - pd.to_datetime(df.arrival_date)).dt.days
    return (~(days <= 182)).astype(int)
