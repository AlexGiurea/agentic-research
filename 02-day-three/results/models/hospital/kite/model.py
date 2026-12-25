import numpy as np, pandas as pd
NUM=['age','long_term_conditions','home_medicines','earlier_stay_days','pulse_d1','pulse_d3','breaths_d1','breaths_d3','upper_pressure_d3','fever_days_d1_d3','lactate_d3','egfr_d3','albumin_d3','haemoglobin_d3','crp_d3','troponin_d1','falls_last_year','weight_kg','nutrition_score']
CAT={'sex':['F','M'],'arrival':['emergency','other hospital','planned'],
 'main_problem':['advanced cancer','heart failure','kidney failure','liver failure','major bleeding','pneumonia','sepsis','stroke'],
 'lives':['alone','care home','with others'],'walks_unaided':['no','yes'],'oxygen_d3':['none','nasal tube','mask','high flow'],'confused_d3':['no','yes']}
def features(df):
    X={}
    for c in NUM:
        X[c]=pd.to_numeric(df[c],errors='coerce') if c in df else pd.Series(np.nan,index=df.index)
    for c in ['crp_d3','troponin_d1']: X[c]=np.log1p(X[c].clip(lower=0))
    X['weight_kg']=X['weight_kg'].where(X['weight_kg']>0)
    for c,vals in CAT.items():
        s=df[c].astype('string').str.strip().str.lower() if c in df else pd.Series(pd.NA,index=df.index,dtype='string')
        for v in vals:
            X[f'{c}={v}']=(s==v.lower()).fillna(False).astype(float)
    return pd.DataFrame(X,index=df.index)
