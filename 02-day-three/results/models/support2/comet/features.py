"""Turns a patient table into the numbers the model uses. One row in, one row out."""
import numpy as np
import pandas as pd

CATEGORIES = {
    'sex': ['female', 'male'],
    'dzgroup': ['ARF/MOSF w/Sepsis', 'CHF', 'COPD', 'Cirrhosis', 'Colon Cancer', 'Coma', 'Lung Cancer', 'MOSF w/Malig'],
    'dzclass': ['ARF/MOSF', 'COPD/CHF/Cirrhosis', 'Cancer', 'Coma'],
    'income': ['$11-$25k', '$25-$50k', '>$50k', 'under $11k'],
    'race': ['asian', 'black', 'hispanic', 'other', 'white'],
    'ca': ['metastatic', 'no', 'yes'],
    'dnr': ['dnr after sadm', 'dnr before sadm', 'no dnr'],
}
NUMERIC = ['age', 'num.co', 'edu', 'scoma', 'aps', 'hday', 'diabetes', 'dementia', 'dnrday', 'meanbp',
           'wblc', 'hrt', 'resp', 'temp', 'pafi', 'alb', 'bili', 'crea', 'sod', 'ph', 'glucose', 'bun',
           'urine', 'adlp', 'adls', 'adlsc']
INPUTS = NUMERIC + list(CATEGORIES)
# 'death' and 'd.time' are the outcome and are never read.


def build(table):
    table = table.reindex(columns=INPUTS)
    out = {}
    for c in NUMERIC:
        out[c] = pd.to_numeric(table[c], errors='coerce').astype(float).replace([np.inf, -np.inf], np.nan)
    missing = pd.DataFrame(out).isna().sum(axis=1)
    for c, values in CATEGORIES.items():
        text = table[c].astype('string').str.strip()
        missing = missing + (~text.isin(values).fillna(False).astype(bool)).astype(int)
        for v in values:
            out[f'{c}={v}'] = (text == v).fillna(False).astype(float)
    B = pd.DataFrame(out, index=table.index)
    B['miss'] = missing.astype(float)
    B['dnr_pre'] = (B['dnrday'] < 0).astype(float)
    B['shock'] = B['hrt'] / B['meanbp'].clip(lower=20)
    B['bun_cr'] = B['bun'] / B['crea'].clip(lower=0.1)
    B['age_aps'] = B['age'] + B['aps']
    B['mbp_dev'] = (B['meanbp'] - 90).abs()
    B['temp_dev'] = (B['temp'] - 37).abs()
    B['hrt_dev'] = (B['hrt'] - 80).abs()
    B['sod_dev'] = (B['sod'] - 139).abs()
    B['ph_dev'] = (B['ph'] - 7.4).abs()
    B['adl_any'] = B['adls'].fillna(B['adlp'])
    return B.values.astype(float)
