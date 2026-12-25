import pandas as pd, numpy as np
NUM=['age','long_term_conditions','home_medicines','earlier_stay_days','pulse_d1','pulse_d3','breaths_d1','breaths_d3',
'upper_pressure_d3','fever_days_d1_d3','lactate_d3','egfr_d3','albumin_d3','haemoglobin_d3','crp_d3','troponin_d1',
'falls_last_year','weight_kg','nutrition_score']
CAT={'sex':['F','M'],'arrival':['emergency','other hospital','planned'],
'main_problem':['advanced cancer','heart failure','kidney failure','liver failure','major bleeding','pneumonia','sepsis','stroke'],
'lives':['alone','care home','with others'],'walks_unaided':['no','yes'],'oxygen_d3':['none','nasal tube','mask','high flow'],
'confused_d3':['no','yes'],'palliative_team':['no','yes'],'feeding_tube':['no','yes']}
# share of each answer in the training patients, used when a cell is empty
FREQ={'sex': {'F': 0.509, 'M': 0.491}, 'arrival': {'emergency': 0.7238, 'other hospital': 0.1907, 'planned': 0.0855}, 'main_problem': {'advanced cancer': 0.1312, 'heart failure': 0.168, 'kidney failure': 0.0783, 'liver failure': 0.0762, 'major bleeding': 0.0742, 'pneumonia': 0.1785, 'sepsis': 0.1738, 'stroke': 0.1198}, 'lives': {'alone': 0.2855, 'care home': 0.1112, 'with others': 0.6033}, 'walks_unaided': {'no': 0.2842, 'yes': 0.7158}, 'oxygen_d3': {'none': 0.499, 'nasal tube': 0.3065, 'mask': 0.1312, 'high flow': 0.0633}, 'confused_d3': {'no': 0.7682, 'yes': 0.2318}, 'palliative_team': {'no': 0.9177, 'yes': 0.0823}, 'feeding_tube': {'no': 0.9037, 'yes': 0.0963}}
def make(d):
    X={}
    for c in NUM:
        X[c]=pd.to_numeric(d[c],errors='coerce') if c in d else pd.Series(np.nan,index=d.index)
    X=pd.DataFrame(X,index=d.index).astype(float)
    X['pulse_change']=X.pulse_d3-X.pulse_d1
    X['breaths_change']=X.breaths_d3-X.breaths_d1
    for c,vals in CAT.items():
        s=d[c].astype('string').str.strip().str.lower() if c in d else pd.Series(pd.NA,index=d.index,dtype='string')
        for v in vals:
            col=(s==v.lower()).fillna(False).astype(float)
            col[~s.isin([w.lower() for w in vals]).fillna(False).astype(bool)]=FREQ[c][v]
            X[f'{c}={v}']=col
    return X
