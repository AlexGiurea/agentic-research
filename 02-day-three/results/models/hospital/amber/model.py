"""Shared feature preparation: only information known by day 3."""
import numpy as np, pandas as pd

NUM = ['age','long_term_conditions','home_medicines','earlier_stay_days','pulse_d1','pulse_d3',
       'breaths_d1','breaths_d3','upper_pressure_d3','fever_days_d1_d3','lactate_d3','egfr_d3',
       'albumin_d3','haemoglobin_d3','crp_d3','troponin_d1','falls_last_year','weight_kg','nutrition_score']
CAT = {'sex':['F','M'],'arrival':['emergency','other hospital','planned'],
       'main_problem':['advanced cancer','heart failure','kidney failure','liver failure','major bleeding','pneumonia','sepsis','stroke'],
       'lives':['alone','care home','with others'],'walks_unaided':['no','yes'],
       'oxygen_d3':['high flow','mask','nasal tube','none'],'confused_d3':['no','yes']}
DATED = ['palliative_team','feeding_tube']  # counted only if dated day 1-3

def features(d):
    X = pd.DataFrame(index=d.index)
    for c in NUM:
        X[c] = pd.to_numeric(d[c], errors='coerce') if c in d else np.nan
    for c, levels in CAT.items():
        s = d[c].astype('string').str.strip().str.lower() if c in d else pd.Series(pd.NA, index=d.index, dtype='string')
        for v in levels:
            X[f'{c}={v}'] = np.where(s.isna(), np.nan, (s == v.lower()).fillna(False).astype(float))
    arrive = pd.to_datetime(d['arrival_date'], errors='coerce', format='mixed') if 'arrival_date' in d else pd.Series(pd.NaT, index=d.index)
    for c in DATED:
        when = pd.to_datetime(d[c+'_date'], errors='coerce', format='mixed') if c+'_date' in d else pd.Series(pd.NaT, index=d.index)
        X[c+'_by_day3'] = ((when - arrive).dt.days <= 2).astype(float)
    X['pulse_change'] = X.pulse_d3 - X.pulse_d1
    X['breaths_change'] = X.breaths_d3 - X.breaths_d1
    for c in ['crp_d3','troponin_d1','lactate_d3']:
        X[c] = np.log1p(X[c].clip(lower=0))
    return X.astype(float)
