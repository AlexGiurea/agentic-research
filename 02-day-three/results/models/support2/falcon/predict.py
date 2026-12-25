"""Usage: python3 predict.py new_patients.csv out.csv
Writes one column, p_alive_6m: chance of being alive 182 days after study day 3.
Never reads `death` or `d.time`. Needs only model.json beside this file."""
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NUM = ['age', 'num.co', 'scoma', 'aps', 'hday', 'diabetes', 'dementia', 'meanbp', 'wblc', 'hrt', 'resp', 'temp',
       'pafi', 'alb', 'bili', 'crea', 'sod', 'ph', 'glucose', 'bun', 'urine', 'adlp', 'adls', 'adlsc']
DZ = ['ARF/MOSF w/Sepsis', 'CHF', 'COPD', 'Lung Cancer', 'MOSF w/Malig', 'Coma', 'Cirrhosis', 'Colon Cancer']
# Used only if dzgroup is empty but the broader dzclass is known (commonest member of the class).
CLASS_TO_GROUP = {'arf/mosf': DZ[0], 'copd/chf/cirrhosis': 'CHF', 'cancer': 'Lung Cancer', 'coma': 'Coma'}
# Blank in these is common and informative ("not measured / not asked"); other blanks get the typical value.
MAY_BE_BLANK = ['pafi', 'alb', 'bili', 'ph', 'glucose', 'bun', 'urine', 'adlp', 'adls']
LOGGED = {'bili': .3, 'crea': 1, 'bun': 1, 'hday': 1, 'glucose': 1, 'wblc': 1, 'urine': 1}


def text(d, c):
    if c not in d:
        return pd.Series('', index=d.index)
    return d[c].astype(object).where(d[c].notna(), '').astype(str).str.strip().str.lower()


def features(d):
    """One row in, one row out; nothing is computed across patients."""
    X = pd.DataFrame(index=d.index)
    for c in NUM:
        X[c] = pd.to_numeric(d[c], errors='coerce').astype(float) if c in d else np.nan
    X = X.replace([np.inf, -np.inf], np.nan)
    X['adlsc'] = X.adlsc.fillna(X.adls).fillna(X.adlp)
    X['male'] = text(d, 'sex').map({'male': 1., 'female': 0.})
    dz = text(d, 'dzgroup').map({g.lower(): g for g in DZ})
    dz = dz.fillna(text(d, 'dzclass').map(CLASS_TO_GROUP))
    ca = text(d, 'ca').map({'no': 0., 'yes': 1., 'metastatic': 2.})
    X['ca'] = ca.fillna(dz.isin(['Lung Cancer', 'Colon Cancer', 'MOSF w/Malig']).astype(float))
    day = pd.to_numeric(d['dnrday'], errors='coerce') if 'dnrday' in d else pd.Series(np.nan, index=d.index)
    dnr = text(d, 'dnr').map({'no dnr': 0., 'dnr after sadm': 1., 'dnr before sadm': 2.})
    X['dnr'] = dnr.fillna(0.)
    # With "no dnr", dnrday only echoes the last day in hospital, so it is ignored.
    X['dnrday'] = day.where(X.dnr > 0, 4.).fillna(2.).astype(float)
    for g in DZ:
        X['g_' + g] = (dz == g).astype(float)
    return X


def fill(X, med):
    X = X.copy()
    for c in X:
        if c not in MAY_BE_BLANK:
            X[c] = X[c].fillna(med[c])
    return X


def cube(z):
    return np.clip(z, 0, None) ** 3


def linear_inputs(X, prep):
    out = {}
    med = prep['med']
    for c in X:
        v = X[c].fillna(med[c])
        if c in prep['spline']:
            s = prep['spline'][c]; k = s['k']
            w = v.clip(s['lo'], s['hi'])
            if c in LOGGED:
                w = np.log(w + LOGGED[c])
            out[c] = w
            if len(k) == 4:
                for j in (0, 1):
                    out[f'{c}~{j}'] = (cube(w - k[j]) - cube(w - k[2]) * (k[3] - k[j]) / (k[3] - k[2])
                                       + cube(w - k[3]) * (k[2] - k[j]) / (k[3] - k[2])) / (k[3] - k[0]) ** 2
        else:
            out[c] = v
    for c in MAY_BE_BLANK:
        out['na~' + c] = X[c].isna().astype(float)
    for g in DZ:
        for c in ['age', 'aps', 'adlsc', 'scoma', 'meanbp']:
            out[f'{g}~{c}'] = X['g_' + g] * (X[c].fillna(med[c]) - med[c])
    out['dnr1'] = (X.dnr == 1) * 1.
    out['dnr2'] = (X.dnr == 2) * 1.
    out['met'] = (X.ca == 2) * 1.
    return pd.DataFrame(out)


def tree_scores(A, trees):
    total = np.zeros(len(A))
    for t in trees:
        f, thr, left, right, nanleft, val = (np.asarray(t[k]) for k in ('f', 't', 'l', 'r', 'n', 'v'))
        node = np.zeros(len(A), int)          # negative = leaf -(i+1)
        while (node >= 0).any():
            i = np.where(node >= 0)[0]; n = node[i]; x = A[i, f[n]]
            go = np.where(np.isnan(x), nanleft[n] == 1, x <= thr[n])
            node[i] = np.where(go, left[n], right[n])
        total += val[-node - 1]
    return total


def score(X, m):
    X = fill(X, m['prep']['med'])[m['cols']]
    Z = linear_inputs(X, m['prep']).values
    a = m['b0'] + Z @ np.array(m['b'])
    b = tree_scores(X.values.astype(float), m['trees']) / m['n_seeds']
    return 1 / (1 + np.exp(-(a + b) / 2))


def main():
    d = pd.read_csv(sys.argv[1], skip_blank_lines=False)
    with open(os.path.join(HERE, 'model.json')) as f:
        m = json.load(f)
    p = score(features(d), m) if len(d) else []
    pd.DataFrame({'p_alive_6m': p}).to_csv(sys.argv[2], index=False)


if __name__ == '__main__':
    main()
