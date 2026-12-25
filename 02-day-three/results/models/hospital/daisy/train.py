"""Rebuilds model.json from patients.csv and checks it. Run: python3 train.py"""
import json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore", category=FutureWarning)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss
from model_lib import *

def label(d):
    n = (pd.to_datetime(d.death_date)-pd.to_datetime(d.arrival_date)).dt.days
    return (~(n <= 182)).astype(int).to_numpy()   # everyone without a death was followed >182 days

def fit(d, y, C=.1):
    F = features(d); X = F[BASE].to_numpy(float)
    c, s = np.nanmean(X, 0), np.nanstd(X, 0)
    X = (X-c)/s; lo, hi = np.nanmin(X, 0), np.nanmax(X, 0)
    mu, S = fit_gauss(X); X = fill(X, mu, S); E = F[list(EARLY.values())].to_numpy(float)
    M = dict(centre=c.tolist(), scale=s.tolist(), low=lo.tolist(), high=hi.tolist(), mu=mu.tolist(), cov=S.tolist(), models={})
    for key in ['00', '10', '01', '11']:
        use = np.array([k == '1' for k in key])
        A = np.hstack([X, E[:, use]]); ok = ~np.isnan(A).any(1)
        m = LogisticRegression(C=C, max_iter=3000).fit(A[ok], y[ok])
        M['models'][key] = dict(b0=float(m.intercept_[0]), b=m.coef_[0].tolist())
    return M

def show(n, y, p): print(f'{n:34s} AUC {roc_auc_score(y,p):.4f}  accuracy {((p>=.5)==y).mean():.4f}  logloss {log_loss(y,p):.4f}', flush=True)

if __name__ == '__main__':
    d = pd.read_csv('patients.csv'); y = label(d)
    late = ['palliative_team','feeding_tube','palliative_team_date','feeding_tube_date']
    P = np.zeros(len(d)); Q = P.copy(); H = P.copy(); rng = np.random.default_rng(1); fa = []
    for tr, te in StratifiedKFold(10, shuffle=True, random_state=7).split(d, y):
        M = fit(d.iloc[tr], y[tr]); t = d.iloc[te]
        P[te] = predict(t, M); Q[te] = predict(t.drop(columns=late), M)
        H[te] = predict(t.mask(rng.random(t.shape) < .15), M); fa.append(roc_auc_score(y[te], P[te]))
    show('10-fold', y, P); show('  without palliative/tube cells', y, Q); show('  with 15% extra empty cells', y, H)
    print('fold sd', np.std(fa))
    yr = pd.to_datetime(d.arrival_date).dt.year >= 2023; M = fit(d[~yr], y[~yr]); show('trained 2021-22, tested 2023+', y[yr], predict(d[yr], M))
    print(pd.DataFrame({'p':P,'y':y}).groupby(pd.cut(P, np.linspace(0,1,11))).agg(n=('y','size'), said=('p','mean'), alive=('y','mean')).round(3))
    k=P>=.5; print('said alive', k.sum(), y[k].mean(), 'said died', (~k).sum(), 1-y[~k].mean())
    for c in ['sex','main_problem','lives']: print(pd.DataFrame({'g':d[c],'p':P,'y':y}).groupby('g').apply(lambda g: pd.Series(dict(n=len(g),said=g.p.mean(),alive=g.y.mean(),auc=roc_auc_score(g.y,g.p)))).round(3))
    M = fit(d, y); json.dump(M, open('model.json', 'w'))
    print(pd.Series(M['models']['11']['b'], BASE+list(EARLY.values())).sort_values().round(3))
