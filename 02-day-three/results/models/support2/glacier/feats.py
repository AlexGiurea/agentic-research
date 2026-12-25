"""Turns the raw patient table into model inputs. Never looks at death, d.time or race."""
import numpy as np, pandas as pd

NUM = ['age','num.co','edu','scoma','aps','hday','diabetes','dementia','dnrday','meanbp','wblc','hrt','resp',
       'temp','pafi','alb','bili','crea','sod','ph','glucose','bun','urine','adlp','adls','adlsc']
DZ = ['ARF/MOSF w/Sepsis','CHF','COPD','Cirrhosis','Colon Cancer','Coma','Lung Cancer','MOSF w/Malig']
DZCLASS = ['ARF/MOSF','COPD/CHF/Cirrhosis','Cancer','Coma']
CA = {'no': 0, 'yes': 1, 'metastatic': 2}
INC = {'under $11k': 0, '$11-$25k': 1, '$25-$50k': 2, '>$50k': 3}
DNR = {'no dnr': 0, 'dnr after sadm': 1, 'dnr before sadm': 2}


def _text(df, c):
    if c not in df:
        return pd.Series(np.nan, index=df.index, dtype=object)
    s = df[c].astype(object)
    return s.where(s.isna(), s.astype(str).str.strip())


def tree_features(df):
    X = pd.DataFrame(index=df.index)
    for c in NUM:
        s = df[c] if c in df else pd.Series(np.nan, index=df.index)
        X[c] = pd.to_numeric(s, errors='coerce').replace([np.inf, -np.inf], np.nan).astype(float)
    X.loc[X.alb > 10, 'alb'] = np.nan
    dz, cl = _text(df, 'dzgroup'), _text(df, 'dzclass')
    for g in DZ:
        X['dz_' + g] = np.where(dz.isna(), np.nan, (dz == g).astype(float))
    for g in DZCLASS:
        X['cl_' + g] = np.where(cl.isna(), np.nan, (cl == g).astype(float))
    X['ca'] = _text(df, 'ca').map(CA).astype(float)
    X['income'] = _text(df, 'income').map(INC).astype(float)
    X['dnr'] = _text(df, 'dnr').map(DNR).astype(float)
    X['male'] = _text(df, 'sex').map({'male': 1.0, 'female': 0.0}).astype(float)
    X.columns = [c.replace(' ', '_').replace('/', '_').replace('.', '_') for c in X.columns]
    return X


def linear_features(X):
    """Same information, reshaped for a simple weighted-sum model (gaps kept as NaN)."""
    L = X.copy()
    for c in ['bili', 'crea', 'bun', 'wblc', 'hday', 'glucose', 'pafi']:
        L[c] = np.log1p(L[c].clip(lower=0))
    L['urine'] = np.sqrt(L['urine'].clip(lower=0))
    L['dnrday'] = 0.0
    L['dnr_after'] = np.where(X.dnr.isna(), np.nan, (X.dnr == 1) * 1.0)
    L['dnr_before'] = np.where(X.dnr.isna(), np.nan, (X.dnr == 2) * 1.0)
    L['dnr_day_01'] = ((X.dnrday <= 1)).astype(float)
    L = L.drop(columns=['dnr', 'dnrday'])
    L['ca_met'] = np.where(X.ca.isna(), np.nan, (X.ca == 2) * 1.0)
    L['ca'] = np.where(X.ca.isna(), np.nan, (X.ca > 0) * 1.0)
    L['coma_any'] = np.where(X.scoma.isna(), np.nan, (X.scoma > 0) * 1.0)
    mid = {'meanbp': 80, 'hrt': 90, 'resp': 22, 'temp': 37, 'sod': 138, 'ph': 7.42, 'wblc': 2.4, 'age': 60}
    for c, m in mid.items():
        L[c + '_dev'] = (L[c] - m) ** 2 if c != 'age' else ((L[c] - m).clip(lower=0)) ** 2
    for c in ['adlp', 'adls', 'edu', 'income', 'alb', 'bili', 'pafi', 'ph', 'bun', 'glucose', 'urine']:
        L['miss_' + c] = X[c].isna().astype(float)
    for g in ['CHF', 'COPD', 'Coma', 'Lung_Cancer', 'Cirrhosis', 'MOSF_w_Malig', 'Colon_Cancer']:
        L['age_x_' + g] = X['dz_' + g] * (X.age - 62)
        L['aps_x_' + g] = X['dz_' + g] * (X.aps - 38)
    return L
