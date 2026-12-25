"""Shared preparation: only facts known by the end of day 3 are used."""
import numpy as np, pandas as pd

CATS = {'sex':['F','M'], 'arrival':['emergency','other hospital','planned'],
 'main_problem':['advanced cancer','heart failure','kidney failure','liver failure','major bleeding','pneumonia','sepsis','stroke'],
 'lives':['alone','care home','with others'], 'walks_unaided':['no','yes'],
 'oxygen_d3':['none','nasal tube','mask','high flow'], 'confused_d3':['no','yes']}
NUMS = ['age','long_term_conditions','home_medicines','earlier_stay_days','pulse_d1','pulse_d3','breaths_d1','breaths_d3',
 'upper_pressure_d3','oxygen_level','fever_days_d1_d3','lactate_d3','egfr_d3','albumin_d3','haemoglobin_d3','crp_d3',
 'troponin_d1','falls_last_year','weight_kg','nutrition_score']

def prepare(df):
    """One row in, one row out; nothing depends on other rows."""
    out = {}
    text = {c: (df[c].astype('string').str.strip() if c in df else pd.Series(pd.NA, index=df.index, dtype='string')) for c in CATS}
    for c in NUMS:
        if c == 'oxygen_level':
            out[c] = text['oxygen_d3'].str.lower().map({v:i for i,v in enumerate(CATS['oxygen_d3'])}).astype('float64')
        else:
            out[c] = pd.to_numeric(df[c], errors='coerce').astype('float64') if c in df else np.nan
    for c, levels in CATS.items():
        if c == 'oxygen_d3': continue
        v = text[c].str.lower().map({l.lower():l for l in levels})
        for l in levels:
            out[f'{c}={l}'] = np.where(v.isna(), np.nan, (v == l).fillna(False).astype(float))
    return pd.DataFrame(out, index=df.index)
