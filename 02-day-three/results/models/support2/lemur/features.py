"""Turns raw patient rows into model inputs. Uses only facts known by day 3 of the study stay."""
import numpy as np
import pandas as pd

NUM = ['age', 'num.co', 'edu', 'scoma', 'aps', 'hday', 'diabetes', 'dementia', 'meanbp', 'wblc',
       'hrt', 'resp', 'temp', 'pafi', 'alb', 'bili', 'crea', 'sod', 'ph', 'glucose', 'bun',
       'urine', 'adlp', 'adls', 'adlsc']
LEVELS = {
    'dzgroup': ['ARF/MOSF w/Sepsis', 'CHF', 'COPD', 'Cirrhosis', 'Colon Cancer', 'Coma', 'Lung Cancer', 'MOSF w/Malig'],
    'dzclass': ['ARF/MOSF', 'COPD/CHF/Cirrhosis', 'Cancer', 'Coma'],
    'ca': ['no', 'yes', 'metastatic'],
    'sex': ['female', 'male'],
}
# Never used, because they are the outcome itself or only known later:
# death, hospdead, d.time, slos, charges, totcst, totmcst, avtisst, sfdm2.
# 'dnr' is used only if the order was in place by day 3. race and income are left out on purpose.
RAW = NUM + list(LEVELS) + ['dnr', 'dnrday']


def _text(s):
    return s.astype('object').where(s.notna(), '').astype(str).str.strip().str.lower()


def build(df):
    df = df.reindex(columns=RAW)
    X = pd.DataFrame(index=df.index)
    for c in NUM:
        X[c] = pd.to_numeric(df[c], errors='coerce').replace([np.inf, -np.inf], np.nan).astype(float)
    for c in ['meanbp', 'hrt', 'resp']:          # zero is not a real reading here
        X[c] = X[c].where(X[c] > 0)
    for c, lv in LEVELS.items():
        t = _text(df[c])
        known = t.isin([v.lower() for v in lv])
        for v in lv:
            X[f'{c}={v}'] = (t == v.lower()).astype(float).where(known)
    t = _text(df['dnr'])
    day = pd.to_numeric(df['dnrday'], errors='coerce').astype(float)
    e = pd.Series(np.nan, index=df.index)
    e[t == 'no dnr'] = 0.0
    e[t == 'dnr before sadm'] = 1.0
    after = t == 'dnr after sadm'
    e[after & (day <= 3)] = 1.0
    e[after & (day > 3)] = 0.0
    X['dnr_by_day3'] = e
    X.columns = [c.replace('/', '_').replace(' ', '_').replace('=', '__') for c in X.columns]
    return X
