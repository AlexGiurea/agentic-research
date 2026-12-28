"""Shared feature preparation: only information known by the end of day 3."""
import numpy as np, pandas as pd

CATS = {'sex':['F','M'], 'arrival':['emergency','other hospital','planned'],
 'main_problem':['advanced cancer','heart failure','kidney failure','liver failure','major bleeding','pneumonia','sepsis','stroke'],
 'lives':['alone','care home','with others'], 'walks_unaided':['no','yes'],
 'oxygen_d3':['none','nasal tube','mask','high flow'], 'confused_d3':['no','yes']}
NUMS = ['age','long_term_conditions','home_medicines','earlier_stay_days','pulse_d1','pulse_d3','breaths_d1',
 'breaths_d3','upper_pressure_d3','fever_days_d1_d3','lactate_d3','egfr_d3','albumin_d3','haemoglobin_d3',
 'crp_d3','troponin_d1','falls_last_year','weight_kg','nutrition_score']
EARLY = ['palliative_team','feeding_tube']   # counted only if dated day 1-3

def features(d, early=True):
    X = {}
    def col(c): return d[c] if c in d.columns else pd.Series(np.nan, index=d.index)
    for c in NUMS:
        X[c] = pd.to_numeric(col(c), errors='coerce').astype(float)
    for c, levels in CATS.items():
        s = col(c).astype('string').str.strip()
        s = s.str.upper() if c == 'sex' else s.str.lower()
        known = s.isin(levels).fillna(False).astype(bool)
        for v in levels:
            X[f'{c}={v}'] = pd.Series(np.where(known, (s == v).fillna(False).astype(float), np.nan), index=d.index)
    for c in ['crp_d3','troponin_d1','lactate_d3']:
        X['log_'+c] = np.log1p(X[c].clip(lower=0))
    if early:
        arrived = pd.to_datetime(col('arrival_date'), errors='coerce', format='mixed')
        for c in EARLY:
            when = pd.to_datetime(col(c + '_date'), errors='coerce', format='mixed')
            X[c + '_by_d3'] = ((when - arrived).dt.days <= 2).astype(float)
    return pd.DataFrame(X, index=d.index)

def early_known(d):
    """Per patient: can we tell whether each team/tube event had happened by day 3?"""
    ok = pd.Series(True, index=d.index)
    blank = lambda c: d[c].isna() if c in d.columns else pd.Series(True, index=d.index)
    arrived = pd.to_datetime(d['arrival_date'], errors='coerce', format='mixed') if 'arrival_date' in d.columns else pd.Series(pd.NaT, index=d.index)
    for c in EARLY:
        said_no = (d[c].astype('string').str.strip().str.lower() == 'no').fillna(False).astype(bool) if c in d.columns else pd.Series(False, index=d.index)
        dated = pd.to_datetime(d[c + '_date'], errors='coerce', format='mixed').notna() if not blank(c + '_date').all() else pd.Series(False, index=d.index)
        ok &= said_no | (dated & arrived.notna())
    return ok.values
