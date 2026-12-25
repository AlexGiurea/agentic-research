"""Usage: python3 predict.py new_patients.csv out.csv
Writes one column, p_alive_6m: chance the patient is alive 182 days after arrival.
Needs model.json (same folder). Each patient is scored on their own."""
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NUM = ['age', 'long_term_conditions', 'home_medicines', 'earlier_stay_days', 'pulse_d1', 'pulse_d3',
       'breaths_d1', 'breaths_d3', 'upper_pressure_d3', 'fever_days_d1_d3', 'lactate_d3', 'egfr_d3',
       'albumin_d3', 'haemoglobin_d3', 'crp_d3', 'troponin_d1', 'falls_last_year', 'weight_kg',
       'nutrition_score']
LOG = ['lactate_d3', 'crp_d3', 'troponin_d1', 'earlier_stay_days']
# column -> (all known answers, answers that get their own indicator)
CAT = {'sex': (['F', 'M'], ['M']),
       'walks_unaided': (['no', 'yes'], ['yes']),
       'confused_d3': (['no', 'yes'], ['yes']),
       'palliative_team': (['no', 'yes'], ['yes']),
       'feeding_tube': (['no', 'yes'], ['yes']),
       'arrival': (['emergency', 'other hospital', 'planned'], ['other hospital', 'planned']),
       'main_problem': (['pneumonia', 'advanced cancer', 'heart failure', 'kidney failure', 'liver failure',
                         'major bleeding', 'sepsis', 'stroke'],
                        ['advanced cancer', 'heart failure', 'kidney failure', 'liver failure',
                         'major bleeding', 'sepsis', 'stroke']),
       'lives': (['with others', 'alone', 'care home'], ['alone', 'care home']),
       'oxygen_d3': (['none', 'nasal tube', 'mask', 'high flow'], ['nasal tube', 'mask', 'high flow'])}


def read(path):
    # keep_default_na=False so the oxygen answer "none" can never be mistaken for an empty cell
    d = pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig', skip_blank_lines=False)
    d.columns = [c.strip() for c in d.columns]
    return d


def features(d, limits):
    """Numeric feature table; NaN where the cell is empty or unreadable."""
    X = {}
    empty = pd.Series([''] * len(d), index=d.index)
    for c in NUM:
        v = pd.to_numeric(d.get(c, empty), errors='coerce').astype(float).replace([np.inf, -np.inf], np.nan)
        v = v.clip(*limits[c])
        X[c] = np.log1p(v) if c in LOG else v
    arr = pd.to_datetime(d.get('arrival_date', empty), errors='coerce')
    for c, (known, own) in CAT.items():
        s = d.get(c, empty).astype(str).str.strip().str.lower()
        if c + '_date' in d:  # only what was known by day 3 counts; a date also fills an empty yes/no
            day = (pd.to_datetime(d[c + '_date'], errors='coerce') - arr).dt.days
            s = s.where(~((s == '') & (day <= 2)), 'yes').where(~(day > 2), 'no')
        ok = s.isin([k.lower() for k in known])
        for v in own:
            X[c + '=' + v] = (s == v.lower()).astype(float).where(ok)
    return pd.DataFrame(X, index=d.index)


def fill(z, S, b):
    """Best guess for missing (standardised) values from the known ones, and leftover uncertainty."""
    m = np.isnan(z)
    if not m.any():
        return z, 0.0
    z, o = z.copy(), ~m
    A = np.linalg.solve(S[np.ix_(o, o)], S[np.ix_(o, m)]).T if o.any() else np.zeros((m.sum(), 0))
    z[m] = A @ z[o]
    C = S[np.ix_(m, m)] - A @ S[np.ix_(o, m)]
    return z, float(b[m] @ C @ b[m])


def predict(d, M):
    X = features(d, M['limits'])[M['names']].values
    mu, sd, S, b = (np.array(M[k]) for k in ('mean', 'sd', 'cov', 'coef'))
    out = []
    for x in X:
        z, v = fill((x - mu) / sd, S, b)
        out.append(1 / (1 + np.exp(-(M['intercept'] + z @ b) / np.sqrt(1 + np.pi * v / 8))))
    return np.array(out)


if __name__ == '__main__':
    with open(os.path.join(HERE, 'model.json')) as f:
        model = json.load(f)
    pd.DataFrame({'p_alive_6m': predict(read(sys.argv[1]), model)}).to_csv(sys.argv[2], index=False)
