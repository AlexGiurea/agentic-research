"""Usage: python3 predict.py new_patients.csv out.csv
Chance that each patient is alive six months (182 days) after arrival. Needs model.json beside this file."""
import json, os, sys
import numpy as np
import pandas as pd

CATS = {'arrival': ['emergency', 'other hospital', 'planned'],
        'main_problem': ['advanced cancer', 'heart failure', 'kidney failure', 'liver failure',
                         'major bleeding', 'pneumonia', 'sepsis', 'stroke'],
        'lives': ['alone', 'care home', 'with others'],
        'oxygen_d3': ['high flow', 'mask', 'nasal tube', 'none']}
YESNO = ['walks_unaided', 'confused_d3', 'palliative_team', 'feeding_tube']
LOG = ['lactate_d3', 'crp_d3', 'troponin_d1']
NUM = ['age', 'long_term_conditions', 'home_medicines', 'earlier_stay_days', 'pulse_d1', 'pulse_d3',
       'breaths_d1', 'breaths_d3', 'upper_pressure_d3', 'fever_days_d1_d3', 'lactate_d3', 'egfr_d3',
       'albumin_d3', 'haemoglobin_d3', 'crp_d3', 'troponin_d1', 'falls_last_year', 'weight_kg',
       'nutrition_score']


def read(path):
    # keep_default_na=False so the word "none" (no oxygen) can never be mistaken for an empty cell
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig')


def features(d):
    """Numeric table; NaN = unknown. Only uses what is known by day 3."""
    def text(c):
        if c not in d:
            return pd.Series('', index=d.index)
        return d[c].astype(str).str.strip().str.lower()
    X = {}
    for c in NUM:
        v = pd.to_numeric(text(c), errors='coerce').replace([np.inf, -np.inf], np.nan)
        X[c] = np.log1p(v.clip(lower=0)) if c in LOG else v
    for c in YESNO:
        X[c] = text(c).map({'yes': 1.0, 'no': 0.0})
    for c in ['palliative_team', 'feeding_tube']:  # flag empty but a date by day 3 is given -> yes
        gap = (pd.to_datetime(text(c + '_date'), errors='coerce')
               - pd.to_datetime(text('arrival_date'), errors='coerce')).dt.days
        X[c] = X[c].mask(X[c].isna() & gap.between(0, 2), 1.0)
    X['male'] = text('sex').map({'m': 1.0, 'f': 0.0})
    for c, levels in CATS.items():
        t = text(c)
        for l in levels[1:]:
            X[c + '=' + l] = (t == l).astype(float).where(t.isin(levels))
    return pd.DataFrame(X, index=d.index).astype(float)


def score(X, m):
    """Logistic model. Unknown values are estimated from the patient's own known values, and the
    uncertainty that leaves pulls the answer towards the middle."""
    mu, S, w = np.array(m['mean']), np.array(m['cov']), np.array(m['coef'])
    A = np.clip(X[m['columns']].to_numpy(float), m['low'], m['high'])  # np.clip keeps NaN
    out = np.empty(len(A))
    for i, x in enumerate(A):
        u, k = np.isnan(x), ~np.isnan(x)
        var = 0.0
        if u.any():
            x = x.copy()
            B = np.linalg.solve(S[np.ix_(k, k)], S[np.ix_(k, u)]).T if k.any() else np.zeros((u.sum(), 0))
            x[u] = mu[u] + B @ (x[k] - mu[k])
            var = max(0.0, w[u] @ (S[np.ix_(u, u)] - B @ S[np.ix_(k, u)]) @ w[u])
        z = m['intercept'] + w @ x
        out[i] = 1 / (1 + np.exp(-z / np.sqrt(1 + np.pi * var / 8)))
    return out


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model.json')) as f:
        model = json.load(f)
    p = score(features(read(sys.argv[1])), model)
    pd.DataFrame({'p_alive_6m': p}).to_csv(sys.argv[2], index=False)
