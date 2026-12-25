"""Turns a patient table into model inputs. Uses only what is known by day 3."""
import numpy as np, pandas as pd

NUM = ['age','num.co','scoma','aps','hday','meanbp','wblc','hrt','resp','temp','pafi','alb',
       'bili','crea','sod','ph','glucose','bun','urine','adlp','adls','diabetes','dementia']
DZ = ['ARF/MOSF w/Sepsis','CHF','COPD','Cirrhosis','Colon Cancer','Coma','Lung Cancer','MOSF w/Malig']
CA = ['no','yes','metastatic']

def early_dnr(df):
    """1 = a do-not-resuscitate order was in place by day 3, 0 = not yet, NaN = unknown.
    Orders written later count as 0, because on day 3 nobody knows about them."""
    n = len(df)
    dnr = (df['dnr'] if 'dnr' in df else pd.Series([None]*n, index=df.index)).astype('object')
    day = pd.to_numeric(df['dnrday'], errors='coerce') if 'dnrday' in df else pd.Series(np.nan, index=df.index)
    out = pd.Series(np.nan, index=df.index, dtype=float)
    out[dnr.eq('no dnr')] = 0
    out[dnr.eq('dnr before sadm')] = 1
    a = dnr.eq('dnr after sadm') & day.notna()
    out[a] = (day[a] <= 3).astype(float)
    return out.values

def make(df):
    X = pd.DataFrame(index=df.index)
    for c in NUM:
        X[c.replace('.', '_')] = pd.to_numeric(df[c], errors='coerce').astype(float) if c in df else np.nan
    g = lambda c: df[c].astype('object') if c in df else pd.Series([None]*len(df), index=df.index, dtype='object')
    X['male'] = g('sex').map({'male': 1.0, 'female': 0.0}).astype(float)
    dz = g('dzgroup')
    for i, v in enumerate(DZ):
        X[f'dz{i}'] = np.where(dz.isna(), np.nan, dz.eq(v).astype(float))
    X['ca'] = g('ca').map({v: float(i) for i, v in enumerate(CA)}).astype(float)
    X['dnr3'] = early_dnr(df)
    return X.reset_index(drop=True)
