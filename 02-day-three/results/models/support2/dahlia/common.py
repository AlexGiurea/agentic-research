"""Shared preparation of the columns. Uses only information known by study day 3."""
import numpy as np
import pandas as pd

NUM = ['age', 'num.co', 'scoma', 'aps', 'hday', 'diabetes', 'dementia', 'meanbp', 'wblc', 'hrt',
       'resp', 'temp', 'pafi', 'alb', 'bili', 'crea', 'sod', 'ph', 'glucose', 'bun', 'urine',
       'adlp', 'adls']
CATS = {
    'sex': ['female', 'male'],
    'dzgroup': ['ARF/MOSF w/Sepsis', 'CHF', 'COPD', 'Cirrhosis', 'Colon Cancer', 'Coma',
                'Lung Cancer', 'MOSF w/Malig'],
    'ca': ['no', 'yes', 'metastatic'],
}
SOCIAL_NUM = ['edu']
SOCIAL_CATS = {'income': ['under $11k', '$11-$25k', '$25-$50k', '>$50k'],
               'race': ['white', 'black', 'hispanic', 'asian', 'other']}


def features(df, social=False):
    """Build the model inputs row by row (no statistics across patients)."""
    def num(c):
        if c not in df.columns:
            return pd.Series(np.nan, index=df.index)
        return pd.to_numeric(df[c], errors='coerce').replace([np.inf, -np.inf], np.nan)

    def text(c):
        if c not in df.columns:
            return pd.Series('', index=df.index)
        return df[c].fillna('').astype(str).str.strip().str.lower()

    out = {c: num(c) for c in NUM + (SOCIAL_NUM if social else [])}
    cats = dict(CATS, **(SOCIAL_CATS if social else {}))
    for c, levels in cats.items():
        v = text(c)
        known = v.isin([l.lower() for l in levels])
        for l in levels:
            out[f'{c}={l}'] = (v == l.lower()).astype(float).where(known, np.nan)
    # "Do not resuscitate" order, counted only if it already existed by day 3.
    status, day = text('dnr'), num('dnrday')
    by3 = (day <= 3)
    before = (status == 'dnr before sadm')
    after = (status == 'dnr after sadm') & by3
    unknown = (status == '') | ((status == 'dnr after sadm') & day.isna())
    out['dnr_by_day3'] = (before | after).astype(float).where(~unknown, np.nan)
    out['dnr_before_study'] = before.astype(float).where(status != '', np.nan)
    return pd.DataFrame(out, index=df.index)
