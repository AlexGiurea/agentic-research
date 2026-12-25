import numpy as np, pandas as pd
# Only things knowable by study day 3. Deliberately left out: death, d.time, hospdead, slos, charges,
# totcst, totmcst, avtisst, dnr, dnrday, sfdm2 (all recorded later, or depend on what happened).
NUM = ['age','num.co','edu','scoma','aps','hday','diabetes','dementia','meanbp','wblc','hrt','resp','temp',
       'pafi','alb','bili','crea','sod','ph','glucose','bun','urine','adlp','adls','adlsc']
CATS = {'sex':['female','male'],
        'dzgroup':['ARF/MOSF w/Sepsis','CHF','COPD','Cirrhosis','Colon Cancer','Coma','Lung Cancer','MOSF w/Malig'],
        'dzclass':['ARF/MOSF','COPD/CHF/Cirrhosis','Cancer','Coma'],
        'race':['asian','black','hispanic','other','white'],
        'ca':['no','yes','metastatic']}
INCOME = ['under $11k','$11-$25k','$25-$50k','>$50k']

def make_X(df):
    """Row-by-row transformation: nothing here depends on the other rows."""
    X = {}
    for c in NUM:
        X[c] = pd.to_numeric(df[c], errors='coerce') if c in df else pd.Series(np.nan, index=df.index)
    text = lambda c: df[c].astype('string').str.strip().str.lower() if c in df else pd.Series(pd.NA, index=df.index, dtype='string')
    inc = text('income')
    X['income'] = inc.map({v.lower(): i for i, v in enumerate(INCOME)}).astype(float)
    for c, levels in CATS.items():
        s = text(c)
        for v in levels:
            X[f'{c}={v}'] = (s == v.lower()).fillna(False).astype(float)
    X = pd.DataFrame(X, index=df.index).astype(float)
    return X
