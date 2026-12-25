"""Turns a patient table into model inputs, using ONLY what is known by day 3.

Deliberately never read (they are only known later, or are the outcome itself):
death, hospdead, slos, d.time, charges, totcst, totmcst, avtisst (averages days 3-25),
sfdm2 (status at 2 months). dnr/dnrday are used only to work out whether a
do-not-resuscitate order was already in place by day 3; later orders are ignored.
"""
import numpy as np
import pandas as pd

NUM = ['age', 'num.co', 'scoma', 'aps', 'hday', 'diabetes', 'dementia',
       'meanbp', 'wblc', 'hrt', 'resp', 'temp', 'pafi', 'alb', 'bili', 'crea',
       'sod', 'ph', 'glucose', 'bun', 'urine', 'adlp', 'adls']
CATS = {
    'dzgroup': ['ARF/MOSF w/Sepsis', 'CHF', 'COPD', 'Cirrhosis', 'Colon Cancer',
                'Coma', 'Lung Cancer', 'MOSF w/Malig'],
    'ca': ['no', 'yes', 'metastatic'],
    'sex': ['female', 'male'],
}
# blood values and counts with long right tails
LOG = ['wblc', 'bili', 'crea', 'glucose', 'bun', 'hday']
DNR_DAY = 3


def _text(df, c):
    if c not in df:
        return pd.Series('', index=df.index)
    return df[c].astype('string').fillna('').str.strip().str.lower()


def _num(df, c):
    if c not in df:
        return pd.Series(np.nan, index=df.index)
    v = pd.to_numeric(df[c], errors='coerce').astype(float)
    return v.replace([np.inf, -np.inf], np.nan)


def make_features(df):
    out = {c: _num(df, c) for c in NUM}
    # one daily-living score: the surrogate's answer, else the patient's own
    out['adl'] = out['adls'].fillna(out['adlp'])
    for c in ('adls', 'adlp'):
        del out[c]
    dnr, day = _text(df, 'dnr'), _num(df, 'dnrday')
    out['dnr_by_day3'] = ((dnr == 'dnr before sadm') |
                          ((dnr == 'dnr after sadm') & (day <= DNR_DAY))).astype(float)
    for c, levels in CATS.items():
        t = _text(df, c)
        for lev in levels:
            col = (t == lev.lower()).astype(float)
            col[~t.isin([l.lower() for l in levels])] = np.nan
            out[f'{c}={lev}'] = col
    X = pd.DataFrame(out)
    for c in LOG:
        X[c] = np.log1p(X[c].clip(lower=0))
    return X
