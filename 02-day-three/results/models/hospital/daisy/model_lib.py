"""Shared code: turns the spreadsheet into numbers and applies the saved model."""
import numpy as np, pandas as pd

NUM = ['age','long_term_conditions','home_medicines','earlier_stay_days','pulse_d1','pulse_d3','breaths_d1',
       'breaths_d3','upper_pressure_d3','fever_days_d1_d3','lactate_d3','egfr_d3','albumin_d3','haemoglobin_d3',
       'crp_d3','troponin_d1','falls_last_year','weight_kg']
LOG = {'lactate_d3','crp_d3','troponin_d1'}
CAT = {'sex':['F','M'],'walks_unaided':['no','yes'],'confused_d3':['no','yes'],
       'arrival':['emergency','other hospital','planned'],'lives':['with others','alone','care home'],
       'oxygen_d3':['none','nasal tube','mask','high flow'],
       'main_problem':['sepsis','advanced cancer','heart failure','kidney failure','liver failure','major bleeding','pneumonia','stroke']}
BASE = NUM + [f'{c}={v}' for c, vs in CAT.items() for v in vs[1:]]
EARLY = {'palliative_team':'pal_by_d3','feeding_tube':'tube_by_d3'}

def _text(d, c):
    if c not in d: return pd.Series(np.nan, index=d.index, dtype=object)
    s = d[c].astype(object)
    return s.where(s.isna(), s.astype(str).str.strip().str.lower())

def features(d):
    """Only things known by the end of day 3. Unknown = NaN."""
    out = {}
    for c in NUM:
        x = pd.to_numeric(d[c], errors='coerce') if c in d else pd.Series(np.nan, index=d.index)
        x = x.astype(float).replace([np.inf, -np.inf], np.nan)
        out[c] = np.log1p(x.clip(lower=0)) if c in LOG else x
    for c, vs in CAT.items():
        s = _text(d, c); known = s.isin([v.lower() for v in vs])
        for v in vs[1:]: out[f'{c}={v}'] = (s == v.lower()).astype(float).where(known)
    day = lambda c: pd.to_datetime(d[c], errors='coerce') if c in d else pd.Series(pd.NaT, index=d.index)
    arr = day('arrival_date')
    for c, name in EARLY.items():
        s = _text(d, c); n = (day(c + '_date') - arr).dt.days
        f = pd.Series(np.nan, index=d.index)
        f[s == 'no'] = 0.0                       # had not happened
        f[n.notna()] = (n[n.notna()] <= 2) * 1.0  # day 1 = arrival, so day 3 = +2; later events are ignored
        out[name] = f
    return pd.DataFrame(out, index=d.index)

def fit_gauss(X, n_iter=25, ridge=1e-3):
    """EM for mean and covariance with gaps in the (standardised) data."""
    mu = np.nanmean(X, 0); Z = np.where(np.isnan(X), mu, X); S = np.cov(Z.T) + ridge*np.eye(X.shape[1])
    miss = np.isnan(X); pats, inv = np.unique(miss, axis=0, return_inverse=True); inv = inv.ravel()
    for _ in range(n_iter):
        C = np.zeros_like(S)
        for k, m in enumerate(pats):
            if not m.any(): continue
            i = np.where(inv == k)[0]; o = ~m
            B = np.linalg.solve(S[np.ix_(o, o)], S[np.ix_(o, m)])
            Z[np.ix_(i, m)] = mu[m] + (X[np.ix_(i, o)] - mu[o]) @ B
            C[np.ix_(m, m)] += len(i)*(S[np.ix_(m, m)] - S[np.ix_(m, o)] @ B)
        mu = Z.mean(0); S = ((Z-mu).T @ (Z-mu) + C)/len(Z) + ridge*np.eye(len(mu))
    return mu, S

def fill(X, mu, S):
    Z = X.copy()
    for r in range(len(X)):
        m = np.isnan(X[r])
        if m.any():
            o = ~m
            Z[r, m] = mu[m] + ((X[r, o]-mu[o]) @ np.linalg.solve(S[np.ix_(o, o)], S[np.ix_(o, m)]) if o.any() else 0)
    return Z

def predict(d, M):
    F = features(d)
    X = (F[BASE].to_numpy(float) - np.array(M['centre'])) / np.array(M['scale'])
    X = np.clip(X, np.array(M['low']), np.array(M['high']))   # typing errors cannot run away
    X = fill(X, np.array(M['mu']), np.array(M['cov']))
    E = F[list(EARLY.values())].to_numpy(float); p = np.empty(len(d))
    for key, m in M['models'].items():                         # which early-care facts are known
        use = np.array([c == '1' for c in key])
        r = (~np.isnan(E) == use).all(1)
        if r.any():
            A = np.hstack([X[r], E[r][:, use]])
            p[r] = 1/(1+np.exp(-(m['b0'] + A @ np.array(m['b']))))
    return np.clip(p, .001, .999)
