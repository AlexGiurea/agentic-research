"""Turns raw patient rows into the numbers the model uses. Only day-3 information is read."""
import numpy as np
import pandas as pd

NUM = ['age', 'num.co', 'scoma', 'aps', 'hday', 'diabetes', 'dementia', 'meanbp', 'wblc', 'hrt',
       'resp', 'temp', 'pafi', 'alb', 'bili', 'crea', 'sod', 'ph', 'glucose', 'bun', 'urine',
       'adlp', 'adls']
GROUPS = ['ARF/MOSF w/Sepsis', 'CHF', 'COPD', 'Cirrhosis', 'Colon Cancer', 'Coma', 'Lung Cancer',
          'MOSF w/Malig']
# Model input names (no special characters)
FEATURES = [c.replace('.', '_') for c in NUM] + ['male'] + ['dz%d' % i for i in range(len(GROUPS))] \
           + ['ca', 'dnr3', 'dnr_before']


def make_features(d):
    def num(c):
        if c not in d:
            return pd.Series(np.nan, index=d.index, dtype=float)
        v = pd.to_numeric(d[c], errors='coerce').astype(float)
        return v.where(np.isfinite(v))

    def text(c):
        if c not in d:
            return pd.Series('', index=d.index)
        return d[c].astype(object).where(d[c].notna(), '').astype(str).str.strip().str.lower()

    X = pd.DataFrame(index=d.index)
    for c in NUM:
        X[c.replace('.', '_')] = num(c)
    X['male'] = text('sex').map({'male': 1., 'female': 0.}).astype(float)
    g = text('dzgroup')
    known = g.isin([v.lower() for v in GROUPS])
    for i, v in enumerate(GROUPS):
        X['dz%d' % i] = (g == v.lower()).astype(float).where(known)
    X['ca'] = text('ca').map({'no': 0., 'yes': 1., 'metastatic': 2.}).astype(float)
    # A do-not-resuscitate order counts only if it was in place by day 3.
    # Orders written later are treated as "none yet", because nobody could know about them on day 3.
    dnr, day = text('dnr'), num('dnrday')
    before = dnr == 'dnr before sadm'
    after = dnr == 'dnr after sadm'
    X['dnr3'] = np.select([before | (after & (day <= 3)), (dnr == 'no dnr') | (after & (day > 3))],
                          [1., 0.], default=np.nan)
    X['dnr_before'] = np.select([before, after | (dnr == 'no dnr')], [1., 0.], default=np.nan)
    return X[FEATURES]
