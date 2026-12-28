"""Shared feature preparation. Each row is prepared on its own."""
import numpy as np, pandas as pd
NUM=['age','long_term_conditions','home_medicines','earlier_stay_days','pulse_d1','pulse_d3','breaths_d1','breaths_d3',
'upper_pressure_d3','fever_days_d1_d3','lactate_d3','egfr_d3','albumin_d3','haemoglobin_d3','crp_d3','troponin_d1',
'falls_last_year','weight_kg','nutrition_score']
CAT={'sex':['F','M'],'arrival':['emergency','other hospital','planned'],
'main_problem':['advanced cancer','heart failure','kidney failure','liver failure','major bleeding','pneumonia','sepsis','stroke'],
'lives':['alone','care home','with others'],'walks_unaided':['no','yes'],'oxygen_d3':['none','nasal tube','mask','high flow'],
'confused_d3':['no','yes'],'palliative_team':['no','yes'],'feeding_tube':['no','yes']}
LOG=['crp_d3','troponin_d1','lactate_d3','earlier_stay_days']

def features(df):
    X={}
    for c in NUM:
        v=pd.to_numeric(df[c],errors='coerce') if c in df else pd.Series(np.nan,index=df.index)
        X[c]=v.astype(float)
    for c in LOG: X[c]=np.log1p(X[c].clip(lower=0))
    X['pulse_change']=X['pulse_d3']-X['pulse_d1']
    X['breaths_change']=X['breaths_d3']-X['breaths_d1']
    for c,levels in CAT.items():
        s=df[c].astype(object).where(df[c].notna(),'').astype(str).str.strip().str.lower() if c in df else pd.Series('',index=df.index)
        for l in levels:
            X[f'{c}={l}']=(s==l.lower()).astype(float).where(s.isin([x.lower() for x in levels]),np.nan)
    return pd.DataFrame(X,index=df.index)
