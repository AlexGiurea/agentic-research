"""python3 predict.py new_patients.csv out.csv
Chance of being alive 182 days after arrival, using only what is known by the end of day 3.
Columns filled in later in the stay (left_to, bill_eur, mobility_score, ...) are deliberately ignored."""
import json, os, sys
import numpy as np
import pandas as pd

NUM = ['age', 'long_term_conditions', 'home_medicines', 'earlier_stay_days', 'pulse_d1', 'pulse_d3', 'breaths_d1',
       'breaths_d3', 'upper_pressure_d3', 'fever_days_d1_d3', 'lactate_d3', 'egfr_d3', 'albumin_d3', 'haemoglobin_d3',
       'crp_d3', 'troponin_d1', 'falls_last_year', 'weight_kg', 'nutrition_score']
LOG = ['earlier_stay_days', 'lactate_d3', 'crp_d3', 'troponin_d1']
CAT = {'sex': ['F', 'M'], 'arrival': ['emergency', 'other hospital', 'planned'],
       'main_problem': ['pneumonia', 'advanced cancer', 'heart failure', 'kidney failure', 'liver failure',
                        'major bleeding', 'sepsis', 'stroke'],
       'lives': ['with others', 'alone', 'care home'], 'walks_unaided': ['no', 'yes'],
       'oxygen_d3': ['none', 'nasal tube', 'mask', 'high flow'], 'confused_d3': ['no', 'yes']}
CARE = ['palliative_team', 'feeding_tube']


def text(d, c):
    if c not in d: return pd.Series(np.nan, index=d.index, dtype=object)
    s = d[c].astype(object).where(d[c].notna())
    return s.map(lambda v: str(v).strip().lower() if isinstance(v, str) and v.strip() else np.nan)


def features(d, care_undated):
    """Numeric table, NaN = unknown. First category of each list is the reference."""
    out = {}
    for c in NUM:
        v = pd.to_numeric(d[c], errors='coerce').astype(float) if c in d else pd.Series(np.nan, index=d.index)
        v = v.where(np.isfinite(v))
        out[c] = np.log1p(v.clip(lower=0)) if c in LOG else v
    for c, levels in CAT.items():
        s = text(d, c); known = s.isin([l.lower() for l in levels])
        for l in levels[1:]:
            out[c + '=' + l] = (s == l.lower()).astype(float).where(known)
    day = lambda c: pd.to_datetime(text(d, c), format='%Y-%m-%d', errors='coerce')
    for c in CARE:  # had it happened by the end of day 3 (arrival day = day 1)?
        s = text(d, c); gap = (day(c + '_date') - day('arrival_date')).dt.days
        v = pd.Series(np.nan, index=d.index)
        v[s == 'no'] = 0.
        v[s == 'yes'] = care_undated[c]   # yes, but date unknown: share that is early
        v[gap.notna()] = (gap[gap.notna()] <= 2).astype(float)
        out[c + '_by_d3'] = v
    return pd.DataFrame(out, index=d.index)


def score(X, m):
    """Log-normal survival model; unknown values are averaged over, given the known ones."""
    from scipy.special import ndtr
    mu, S, w = (np.array(m[k]) for k in ('mean', 'cov', 'coef'))
    X = X[m['names']].to_numpy(float).clip(m['low'], m['high'])
    p = np.empty(len(X))
    for i, x in enumerate(X):
        u = np.isnan(x); k = ~u; e = np.where(u, 0., x - mu); var = 0.
        if u.any():
            G = np.linalg.solve(S[np.ix_(k, k)], S[np.ix_(k, u)]) if k.any() else np.zeros((0, u.sum()))
            e[u] = e[k] @ G
            var = max(0., w[u] @ (S[np.ix_(u, u)] - S[np.ix_(u, k)] @ G) @ w[u])
        p[i] = ndtr((m['intercept'] + e @ w - np.log(182.5)) / np.sqrt(m['sigma'] ** 2 + var))
    return p


if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, 'model.json')) as f: model = json.load(f)
    d = pd.read_csv(sys.argv[1], dtype=str, encoding='utf-8-sig')
    p = score(features(d, model['care_undated']), model)
    pd.DataFrame({'p_alive_6m': np.round(p, 5)}).to_csv(sys.argv[2], index=False)
