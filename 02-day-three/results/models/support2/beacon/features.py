"""Turns rows in the patients.csv layout into model numbers. Each row is handled on its own."""
import numpy as np, pandas as pd

NUM = ['age','num.co','edu','scoma','aps','hday','diabetes','dementia','dnrday','meanbp','wblc','hrt',
       'resp','temp','pafi','alb','bili','crea','sod','ph','glucose','bun','urine','adlp','adls','adlsc']
CAT = {'sex':['female','male'],
       'dzgroup':['ARF/MOSF w/Sepsis','CHF','COPD','Cirrhosis','Colon Cancer','Coma','Lung Cancer','MOSF w/Malig'],
       'ca':['no','yes','metastatic'],
       'dnr':['no dnr','dnr after sadm','dnr before sadm'],
       'income':['under $11k','$11-$25k','$25-$50k','>$50k']}
# race is deliberately not used; dzclass only repeats dzgroup; death and d.time are the answer.
COLUMNS = NUM + [f'{c}={v}' for c, vs in CAT.items() if c != 'income' for v in vs] + ['income']

def make_features(df):
    out = {}
    for c in NUM:
        s = df[c] if c in df else pd.Series(np.nan, index=df.index)
        out[c] = pd.to_numeric(s, errors='coerce').astype(float).replace([np.inf,-np.inf], np.nan)
    for c, values in CAT.items():
        s = df[c] if c in df else pd.Series(np.nan, index=df.index)
        s = s.astype('string').str.strip().str.lower()
        known = s.isin([v.lower() for v in values]).fillna(False).to_numpy(bool)
        if c == 'income':
            order = {v.lower(): i for i, v in enumerate(values)}
            out[c] = s.map(order).astype(float)
        else:
            for v in values:
                hit = (s == v.lower()).fillna(False).to_numpy(bool).astype(float)
                out[f'{c}={v}'] = np.where(known, hit, np.nan)
    return pd.DataFrame(out, index=df.index)[COLUMNS]

def target(df):
    return (~((df['death']==1) & (df['d.time']<=182))).astype(int).to_numpy()
