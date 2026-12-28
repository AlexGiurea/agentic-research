"""Fits the final model, writes model.json, and writes page.html from page_template.html."""
import json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
from features import build, target, CATS, DAY3_FLAGS

d = pd.read_csv('patients.csv'); y = target(d); d = d[y.notna()]; y = y.dropna().astype(int).values
X = build(d)

def fit(X, y, C=0.1):
    med = X.median(); gaps = [c for c in X.columns if X[c].isna().any()]
    Z = np.hstack([X.fillna(med).values, X[gaps].isna().values.astype(float)])
    mu, sd = Z.mean(0), Z.std(0); sd[sd == 0] = 1
    m = LogisticRegression(C=C, max_iter=5000).fit((Z - mu) / sd, y)
    w = m.coef_[0] / sd
    return {'columns': list(X.columns), 'median': med.tolist(), 'gap_columns': gaps,
            'weights': w.tolist(), 'intercept': float(m.intercept_[0] - w @ mu), 'mean': mu.tolist()}

def prob(model, X):
    A = X[model['columns']]
    Z = np.hstack([A.fillna(pd.Series(model['median'], index=A.columns)).values,
                   A[model['gap_columns']].isna().values.astype(float)])
    return 1 / (1 + np.exp(-(model['intercept'] + Z @ np.array(model['weights']))))

def cv(X):
    p = np.zeros(len(y))
    for r in range(3):
        for tr, te in StratifiedKFold(10, shuffle=True, random_state=r).split(X, y):
            p[te] += prob(fit(X.iloc[tr], y[tr]), X.iloc[te]) / 3
    return p

if __name__ == '__main__':
    p = cv(X)
    print('CV', roc_auc_score(y, p), accuracy_score(y, p >= .5), brier_score_loss(y, p))
    for C in (0.03, 0.3):
        q = np.zeros(len(y))
        for tr, te in StratifiedKFold(10, shuffle=True, random_state=0).split(X, y):
            q[te] = prob(fit(X.iloc[tr], y[tr], C), X.iloc[te])
        print('C', C, roc_auc_score(y, q))
    print('without day-3 care decisions', roc_auc_score(y, cv(X.drop(columns=[f + '_by_d3' for f in DAY3_FLAGS]))))
    late = d.copy()
    Xl = X.copy()
    for c in ['lactate_peak', 'antibiotic_days', 'nurse_hours', 'mobility_score', 'ward_moves', 'bill_eur']:
        Xl[c] = late[c]
    print('with later information (not usable on day 3)', roc_auc_score(y, cv(Xl)))
    print('calibration (predicted band: mean predicted, share alive, n)')
    for lo in np.arange(0, 1, .1):
        m = (p >= lo) & (p < lo + .1)
        print(round(lo, 1), p[m].mean().round(3), y[m].mean().round(3), m.sum())
    for name, m in [('<15%', p < .15), ('15-85%', (p >= .15) & (p <= .85)), ('>85%', p > .85)]:
        print(name, m.mean(), y[m].mean())
    for c in ['main_problem', 'sex', 'lives']:
        for v, g in d.groupby(c):
            i = d[c].values == v
            print(c, v, i.sum(), round(roc_auc_score(y[i], p[i]), 3), round(p[i].mean(), 3), round(y[i].mean(), 3))
    for lo, hi in [(0, 59), (60, 79), (80, 200)]:
        i = d.age.between(lo, hi).values
        print('age', lo, hi, i.sum(), roc_auc_score(y[i], p[i]), p[i].mean(), y[i].mean())
    model = fit(X, y)
    model['ranges'] = {c: [float(X[c].min()), float(X[c].max())] for c in X.columns}
    json.dump(model, open('model.json', 'w'))
    page = open('page_template.html').read().replace('__MODEL__', json.dumps(model)).replace('__CATS__', json.dumps(CATS))
    open('page.html', 'w').write(page)
