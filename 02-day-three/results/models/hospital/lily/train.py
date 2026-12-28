"""Builds model.json from patients.csv."""
import json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from predict import features, fill


def target(d):
    # nobody in the file was lost to follow-up before day 182
    t = (pd.to_datetime(d.last_news_date) - pd.to_datetime(d.arrival_date)).dt.days
    assert not ((t < 182) & d.death_date.isna()).any()
    return ((t > 182) | d.death_date.isna()).astype(int).to_numpy()


def fit(d, y, C=0.05):
    F = features(d); x = F.to_numpy(float)
    lo, hi = np.nanquantile(x, .001, axis=0), np.nanquantile(x, .999, axis=0)
    x = np.clip(x, lo, hi)
    mean, sd = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
    Z = (x - mean) / sd
    cov = np.eye(Z.shape[1])
    for _ in range(6):
        cov = np.cov(fill(Z, cov), rowvar=False) + 0.01 * np.eye(Z.shape[1])
    m = LogisticRegression(C=C, max_iter=1000).fit(fill(Z, cov), y)
    return dict(columns=list(F.columns), low=lo.tolist(), high=hi.tolist(), mean=mean.tolist(), sd=sd.tolist(),
                cov=cov.tolist(), coef=m.coef_[0].tolist(), intercept=float(m.intercept_[0]))


if __name__ == '__main__':
    d = pd.read_csv('patients.csv')
    with open('model.json', 'w') as f:
        json.dump(fit(d, target(d)), f)
