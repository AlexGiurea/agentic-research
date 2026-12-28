"""Shared code: turn a spreadsheet into model inputs using only what is known by day 3."""
import numpy as np, pandas as pd

NUM = ['age','long_term_conditions','home_medicines','earlier_stay_days','pulse_d1','pulse_d3',
       'breaths_d1','breaths_d3','upper_pressure_d3','fever_days_d1_d3','lactate_d3','egfr_d3',
       'albumin_d3','haemoglobin_d3','crp_d3','troponin_d1','falls_last_year','weight_kg']
LOG = ['lactate_d3','crp_d3','troponin_d1']
CAT = {'sex':['F','M'], 'arrival':['emergency','other hospital','planned'],
       'main_problem':['advanced cancer','heart failure','kidney failure','liver failure',
                       'major bleeding','pneumonia','sepsis','stroke'],
       'lives':['alone','care home','with others'], 'walks_unaided':['no','yes'],
       'oxygen_d3':['high flow','mask','nasal tube','none'], 'confused_d3':['no','yes']}
FLAG = {'palliative_by_d3':('palliative_team','palliative_team_date'),
        'feeding_tube_by_d3':('feeding_tube','feeding_tube_date')}

def features():
    # two-value columns need one indicator; others get one per value
    out = list(NUM)
    for c, v in CAT.items():
        out += [f'{c}={x}' for x in (v[1:] if len(v) == 2 else v)]
    return out + list(FLAG)

def _col(df, c):
    return df[c] if c in df else pd.Series(np.nan, index=df.index, dtype=object)

def encode(df):
    """One row in -> one row out, NaN where unknown. Day 1 = arrival, so day 3 = arrival + 2 days."""
    Z = {}
    for c in NUM:
        x = pd.to_numeric(_col(df, c), errors='coerce').astype(float).replace([np.inf,-np.inf], np.nan)
        Z[c] = np.log1p(x.clip(lower=0)) if c in LOG else x
    for c, v in CAT.items():
        s = _col(df, c).astype('string').str.strip()
        s = s.str.upper() if c == 'sex' else s.str.lower()
        known = s.isin(v).fillna(False).astype(bool)
        for x in (v[1:] if len(v) == 2 else v):
            Z[f'{c}={x}'] = (s == x).fillna(False).astype(float).where(known)
    arr = pd.to_datetime(_col(df, 'arrival_date'), errors='coerce', format='mixed')
    for name, (yn, dt) in FLAG.items():
        t = pd.to_datetime(_col(df, dt), errors='coerce', format='mixed')
        s = _col(df, yn).astype('string').str.strip().str.lower()
        f = ((t - arr).dt.days <= 2).astype(float).where(t.notna() & arr.notna())
        # no date and "no" -> 0; "yes" with no usable date -> timing unknown -> left empty
        Z[name] = f.mask(f.isna() & t.isna() & (s == 'no').fillna(False).astype(bool), 0.0)
    return pd.DataFrame(Z, index=df.index)[features()].to_numpy(float)

def fit_gaussian(Z, iters=30, ridge=0.02):
    """Mean, sd and correlation of the inputs with blanks handled by EM (used only to fill blanks)."""
    mu, sd = np.nanmean(Z, 0), np.nanstd(Z, 0)
    X = (Z - mu) / sd; M = np.isnan(X); p = X.shape[1]
    m, S = np.zeros(p), np.eye(p)
    pats, inv = np.unique(M, axis=0, return_inverse=True); inv = np.ravel(inv)
    for _ in range(iters):
        F = np.where(M, 0, X); C = np.zeros((p, p))
        for k, pt in enumerate(pats):
            if not pt.any(): continue
            r = np.where(inv == k)[0]; o = ~pt
            B = np.linalg.solve(S[np.ix_(o, o)], S[np.ix_(o, pt)])
            F[np.ix_(r, pt)] = m[pt] + (X[np.ix_(r, o)] - m[o]) @ B
            C[np.ix_(pt, pt)] += len(r) * (S[np.ix_(pt, pt)] - S[np.ix_(pt, o)] @ B)
        m = F.mean(0); S = (F - m).T @ (F - m) / len(X) + C / len(X) + ridge * np.eye(p)
    return mu, sd, m, S

def fill(Z, g):
    """Standardise and fill each patient's blanks from that same patient's other values."""
    mu, sd, m, S = g
    X = (Z - mu) / sd
    for i in np.where(np.isnan(X).any(1))[0]:
        u = np.isnan(X[i]); o = ~u
        X[i, u] = m[u] + (S[np.ix_(u, o)] @ np.linalg.solve(S[np.ix_(o, o)], X[i, o] - m[o]) if o.any() else 0)
    return X
