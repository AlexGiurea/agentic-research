"""Rebuilds model.json from patients.csv and prints the test results used in report.md."""
import json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from predict import NUM, CAT, EVENTS, FEATURES, encode, fill, predict

def outcome(d):
    A = pd.to_datetime(d.arrival_date)
    days = (pd.to_datetime(d.death_date) - A).dt.days
    last = (pd.to_datetime(d.last_news_date) - A).dt.days
    assert not (days.isna() & (last < 182)).any()      # everyone was followed for 182+ days or died
    return (~(days <= 182)).astype(int).to_numpy()

def fit(d, y, C=0.1):
    limits = {c: [float(d[c].astype(float).min()), float(d[c].astype(float).max())] for c in NUM}
    X = encode(d, limits)
    miss = np.isnan(X); mean = np.nanmean(X, 0); F = np.where(miss, mean, X)
    ridge = 1e-4 * np.diag(F.var(0)); cov = np.cov(F.T, bias=True) + ridge
    pats, inv = np.unique(miss, axis=0, return_inverse=True); inv = inv.ravel()
    for _ in range(25):                                # EM for mean and covariance with gaps
        extra = np.zeros_like(cov)
        for j, m in enumerate(pats):
            if not m.any(): continue
            r = inv == j; k = ~m
            B = np.linalg.solve(cov[np.ix_(k, k)], cov[np.ix_(k, m)])
            F[np.ix_(r, m)] = mean[m] + (X[np.ix_(r, k)] - mean[k]) @ B
            extra[np.ix_(m, m)] += r.sum() * (cov[np.ix_(m, m)] - cov[np.ix_(m, k)] @ B)
        mean = F.mean(0); cov = np.cov(F.T, bias=True) + extra / len(F) + ridge
    F = fill(X, mean, cov); s = F.std(0)
    lr = LogisticRegression(alpha=1 / C, max_iter=5000).fit((F - mean) / s, y)
    coef = lr.coef_[0] / s
    return dict(features=FEATURES, limits=limits, mean=mean.tolist(), cov=cov.tolist(),
                coef=coef.tolist(), intercept=float(lr.intercept_[0] - coef @ mean))

def show(name, y, p):
    print(f'{name:34s} n={len(y)} AUC={roc_auc_score(y,p):.4f} acc={((p>=.5)==y).mean():.4f} '
          f'brier={brier_score_loss(y,p):.4f} logloss={log_loss(y,p):.4f}', flush=True)

if __name__ == '__main__':
    d = pd.read_csv('patients.csv', dtype=str); y = outcome(d)
    ps = []
    for C in (0.01, 0.1, 1):
        for seed in range(3 if C == .1 else 1):
            p = np.zeros(len(d))
            for a, b in StratifiedKFold(10, shuffle=True, random_state=seed).split(d, y):
                p[b] = predict(d.iloc[b], fit(d.iloc[a], y[a], C))
            show(f'10-fold C={C} seed={seed}', y, p)
            if C == .1: ps.append(p)
    p = ps[0]
    rng = np.random.default_rng(0); bs = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y)); bs.append((roc_auc_score(y[i], p[i]), ((p[i] >= .5) == y[i]).mean()))
    print('95% ranges AUC, acc', np.percentile(bs, [2.5, 97.5], axis=0).round(3).tolist())
    A = pd.to_datetime(d.arrival_date); late = (A >= '2023-01-01').to_numpy(); early = (A < '2022-07-01').to_numpy()
    show('time test: <Jul 2022 -> 2023+', y[late], predict(d[late], fit(d[early], y[early])))
    print('calibration'); g = np.minimum((p * 10).astype(int), 9)
    print(pd.DataFrame(dict(g=g, p=p, y=y)).groupby('g').agg(n=('y', 'size'), predicted=('p', 'mean'), alive=('y', 'mean')).round(3))
    print('confusion alive/dead x said alive/dead', [(int(((y==t)&((p>=.5)==u)).sum())) for t in (1,0) for u in (1,0)])
    for c in ('main_problem', 'sex', 'arrival', 'lives'):
        for v, i in d.groupby(c).groups.items(): show(f'  {c}={v}', y[i], p[i])
    age = d.age.astype(int)
    for lo, hi in ((0, 60), (60, 75), (75, 120)):
        i = ((age >= lo) & (age < hi)).to_numpy(); show(f'  age {lo}-{hi-1}', y[i], p[i])
    M = fit(d, y); json.dump(M, open('model.json', 'w'))
    s = np.sqrt(np.diag(M['cov']))
    print(pd.Series(np.array(M['coef']) * s, FEATURES).sort_values().round(3).to_string())
