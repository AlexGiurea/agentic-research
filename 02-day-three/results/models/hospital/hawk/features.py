import numpy as np, pandas as pd
# Only things known by the end of day 3 (day 1 = arrival, so day 3 = arrival + 2).
NUM = ['age','long_term_conditions','home_medicines','earlier_stay_days','pulse_d1','pulse_d3','breaths_d1','breaths_d3',
       'upper_pressure_d3','fever_days_d1_d3','lactate_d3','egfr_d3','albumin_d3','haemoglobin_d3','crp_d3','troponin_d1',
       'falls_last_year','weight_kg']
LOG = ['lactate_d3','crp_d3','troponin_d1','earlier_stay_days']
CATS = {'sex':['F','M'],'arrival':['emergency','other hospital','planned'],
        'main_problem':['advanced cancer','heart failure','kidney failure','liver failure','major bleeding','pneumonia','sepsis','stroke'],
        'lives':['alone','care home','with others'],'walks_unaided':['yes'],
        'confused_d3':['yes']}
OXY = {'none':0,'nasal tube':1,'mask':2,'high flow':3}

def col(df, c):
    return df[c] if c in df.columns else pd.Series(np.nan, index=df.index, dtype=object)

def text(df, c):
    s = col(df, c)
    return s.where(s.isna(), s.astype(str).str.strip().str.lower())

def build(df):
    out = {}
    for c in NUM:
        v = pd.to_numeric(col(df, c), errors='coerce').astype(float).replace([np.inf,-np.inf], np.nan)
        out[c] = np.log1p(v.clip(lower=0)) if c in LOG else v
    out['oxygen'] = text(df,'oxygen_d3').map(OXY).astype(float)
    for c, vals in CATS.items():
        s = text(df, c)
        for v in vals:
            out[f'{c}={v}'] = (s == v.lower()).astype(float).where(s.notna())
    arr = pd.to_datetime(col(df,'arrival_date'), errors='coerce')
    for new, c in [('palliative_by_d3','palliative_team'),('tube_by_d3','feeding_tube')]:
        days = (pd.to_datetime(col(df,c+'_date'), errors='coerce') - arr).dt.days
        v = (days <= 2).astype(float)                       # happened after day 3 = "not yet"
        undated = days.isna() & ((text(df,c) == 'yes') | col(df,c+'_date').notna())
        out[new] = v.where(~undated)                        # happened, but unclear when = unknown
    return pd.DataFrame(out, index=df.index)

def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=['','NA','N/A','NaN','nan'])
