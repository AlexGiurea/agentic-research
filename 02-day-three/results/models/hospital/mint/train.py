"""Checks the method on held-back patients, then fits on everyone and writes model.json."""
import json, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score as auc, brier_score_loss
from predict import read, features, score

def fit(X, y, C=.1):
    A = X.to_numpy(float); lo, hi = np.nanquantile(A, .001, axis=0), np.nanquantile(A, .999, axis=0)
    A = np.clip(A, lo, hi); miss = np.isnan(A); mu = np.nanmean(A, 0); F = np.where(miss, mu, A); S = np.cov(F.T)
    pats = {}
    for i, r in enumerate(miss): pats.setdefault(r.tobytes(), []).append(i)
    for _ in range(15):                                   # EM for mean and covariance
        extra = np.zeros_like(S)
        for idx in pats.values():
            u = miss[idx[0]]; k = ~u
            if not u.any(): continue
            B = np.linalg.solve(S[np.ix_(k, k)], S[np.ix_(k, u)]).T
            F[np.ix_(idx, u)] = mu[u] + (F[np.ix_(idx, k)] - mu[k]) @ B.T
            extra[np.ix_(u, u)] += len(idx) * (S[np.ix_(u, u)] - B @ S[np.ix_(k, u)])
        mu = F.mean(0); S = (F - mu).T @ (F - mu) / len(F) + extra / len(F) + 1e-6 * np.diag(F.var(0))
    sd = F.std(0); l = LogisticRegression(C=C, max_iter=5000).fit((F - mu) / sd, y); w = l.coef_[0] / sd
    return dict(columns=list(X), mean=mu.tolist(), cov=S.tolist(), low=lo.tolist(), high=hi.tolist(),
                coef=w.tolist(), intercept=float(l.intercept_[0] - w @ mu))

if __name__ == '__main__':
    d = read('patients.csv'); X = features(d); arr = pd.to_datetime(d.arrival_date)
    days = (pd.to_datetime(d.last_news_date) - arr).dt.days
    assert (days[d.death_date == ''] > 182).all()         # nobody lost to follow-up early
    y = (days > 182).astype(int).to_numpy(); print('alive', y.mean(), len(y))
    rng = np.random.default_rng(0)
    def rep(n, y, p): print(f'{n:22s} n={len(y)} alive={y.mean():.3f} auc={auc(y,p):.4f} acc={((p>=.5)==y).mean():.4f} brier={brier_score_loss(y,p):.4f} meanp={p.mean():.3f}')
    for C in (.003, .01, .03, .1, 1):
        P = np.zeros(len(y)); fa = []
        for tr, te in RepeatedStratifiedKFold(n_splits=10, n_repeats=2, random_state=1).split(X, y):
            p = score(X.iloc[te], fit(X.iloc[tr], y[tr], C)); P[te] += p / 2; fa.append((auc(y[te], p), ((p >= .5) == y[te]).mean()))
        print(C, np.mean(fa, 0).round(4), np.std(fa, 0).round(4))
        if C == .1: keep = P
    P = keep; rep('10-fold', y, P)
    print(pd.DataFrame({'p': P, 'y': y}).groupby(pd.cut(P, np.arange(0, 1.01, .1))).agg(['mean', 'size']).round(3))
    for c in ['main_problem', 'arrival', 'sex', 'lives', 'oxygen_d3', 'palliative_team', 'feeding_tube']:
        for v in sorted(d[c].unique()): i = (d[c] == v).to_numpy(); rep(c + ':' + v, y[i], P[i])
    ag = d.age.astype(float)
    for a, b in ((0, 60), (60, 75), (75, 85), (85, 120)): i = ((ag >= a) & (ag < b)).to_numpy(); rep(f'age {a}-{b}', y[i], P[i])
    tr = (arr < '2023-01-01').to_numpy(); m = fit(X[tr], y[tr])  # learn on 2021-22, test on 2023 onwards
    rep('time split', y[~tr], score(X[~tr], m))
    for f in (.1, .3, .6): rep(f'time, {f} blanked', y[~tr], score(X[~tr].mask(rng.random(X[~tr].shape) < f), m))
    Z = X[~tr].copy(); Z['egfr_d3'] = np.nan; rep('time, no egfr', y[~tr], score(Z, m))
    m2 = fit(X, y); json.dump(m2, open('model.json', 'w'))
    print(pd.Series(np.array(m2['coef']) * np.sqrt(np.diag(m2['cov'])), m2['columns']).sort_values().round(2).to_string())
