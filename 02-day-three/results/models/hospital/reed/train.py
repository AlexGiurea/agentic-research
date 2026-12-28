"""Rebuilds model.json from patients.csv and prints the test results."""
import os
os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = '1'
import json, sys, warnings; warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold
from predict import *

def outcome(d):
    days = (pd.to_datetime(d.last_news_date) - pd.to_datetime(d.arrival_date)).dt.days
    dead = d.death_date.ne('')
    assert not (~dead & (days < 182)).any()   # nobody lost to follow-up before day 182
    return (~(dead & (days <= 182))).astype(int).values

def fit(d, y, C=.03):
    lim = {c: [float(f(pd.to_numeric(d[c]))) for f in (np.nanmin, np.nanmax)] for c in NUM}
    X = features(d, lim); mu, sd = X.mean().values, X.std().values
    Z = (X.values - mu) / sd; p = Z.shape[1]; S = np.eye(p); miss = np.isnan(Z)
    m = np.zeros(p)
    pat = {}
    for i, r in enumerate(miss): pat.setdefault(r.tobytes(), []).append(i)
    for _ in range(15):   # EM for a multivariate normal with gaps
        F, C0 = Z.copy(), np.zeros((p, p))
        for idx in pat.values():
            k = miss[idx[0]]; o = ~k
            if not k.any(): continue
            A = np.linalg.solve(S[np.ix_(o, o)], S[np.ix_(o, k)]).T
            F[np.ix_(idx, k)] = m[k] + (Z[np.ix_(idx, o)] - m[o]) @ A.T
            C0[np.ix_(k, k)] += len(idx) * (S[np.ix_(k, k)] - A @ S[np.ix_(o, k)])
        m = F.mean(0); S = ((F - m).T @ (F - m) + C0) / len(F) + 1e-6 * np.eye(p)
    mu = mu + m * sd; F = F - m
    lr = LogisticRegression(C=C, max_iter=3000).fit(F, y)
    return dict(names=list(X.columns), limits=lim, mean=mu.tolist(), sd=sd.tolist(), cov=S.tolist(),
                coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]))

def scores(y, p): return [roc_auc_score(y, p), accuracy_score(y, p >= .5), brier_score_loss(y, p), log_loss(y, p)]

if __name__ == '__main__':
    d = read(os.path.join(HERE, 'patients.csv')).sort_values(['arrival_date', 'patient']).reset_index(drop=True); y = outcome(d)
    dev, te = np.arange(4800), np.arange(4800, len(d))
    for C in (.003, .01, .03, .1, 1):
        r = [scores(y[b], predict(d.iloc[b], fit(d.iloc[a], y[a], C))) for a, b in StratifiedKFold(5, shuffle=True, random_state=1).split(d.iloc[dev], y[dev])]
        print('CV on earlier 4800, C', C, np.mean(r, 0).round(4))
    if '--test' not in sys.argv: sys.exit()
    M = fit(d.iloc[dev], y[dev]); t = d.iloc[te]; yt = y[te]; p = predict(t, M)
    print('TEST latest 1200, from', t.arrival_date.min(), scores(yt, p), 'alive', yt.mean())
    rng = np.random.default_rng(0); B = [rng.integers(0, 1200, 1200) for _ in range(1000)]
    print('95% CI', np.percentile([scores(yt[i], p[i])[:2] for i in B], [2.5, 97.5], axis=0).round(3))
    print('age only AUC', roc_auc_score(yt, -pd.to_numeric(t.age)))
    print('sens/spec (alive said alive, dead said dead)', (p >= .5)[yt == 1].mean(), (p < .5)[yt == 0].mean())
    g = pd.DataFrame(dict(p=p, y=yt)); print(g.groupby(pd.cut(p, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1])).agg(n=('y', 'size'), said=('p', 'mean'), alive=('y', 'mean')).round(3))
    for c in ('main_problem', 'sex', 'lives', 'palliative_team'):
        for v, i in g.groupby(t[c].values).groups.items(): print(c, repr(v), len(i), 'said %.3f alive %.3f' % (p[i].mean(), yt[i].mean()), 'auc/acc', np.round(scores(yt[i], p[i])[:2], 3))
    old = pd.to_numeric(t.age).values
    for lo, hi in ((0, 60), (60, 70), (70, 80), (80, 120)):
        i = (old >= lo) & (old < hi); print('age', lo, hi, i.sum(), 'said %.3f alive %.3f' % (p[i].mean(), yt[i].mean()), np.round(scores(yt[i], p[i])[:2], 3))
    for f in (.1, .3, .5, .8):
        q = t.copy(); mask = rng.random((len(q), len(NUM) + len(CAT))) < f
        for j, c in enumerate(NUM + list(CAT)): q.loc[mask[:, j], c] = ''
        print('extra blanks', f, np.round(scores(yt, predict(q, M)), 3))
    q = t.copy(); q['egfr_d3'] = ''; print('without eGFR', np.round(scores(yt, predict(q, M)), 3))
    json.dump(fit(d, y), open(os.path.join(HERE, 'model.json'), 'w'))
