"""Tests the model, then fits it on all patients and writes model.json and index.html."""
import json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
from model import *

d = pd.read_csv('patients.csv')
days = lambda c: (pd.to_datetime(d[c]) - pd.to_datetime(d.arrival_date)).dt.days
alive = (~(days('death_date') <= 182)).astype(int)
assert ((days('last_news_date') >= 182) | (alive == 0)).all()  # everyone's six-month status is known
y = alive.to_numpy()
x = features(d)

def fit(x, y):
    fs, cols = [], []
    for name in x:
        v = x[name].to_numpy(float)
        f = {'name': name, 'min': float(np.nanmin(v)), 'max': float(np.nanmax(v))}
        if name in LOG: v = np.log1p(v)
        f['fill'] = float(np.nanmedian(v)) if name in NUM else float(np.nanmean(v))
        v = np.where(np.isnan(v), f['fill'], v)
        f['mean'], f['scale'] = float(v.mean()), float(v.std()) or 1.0
        fs.append(f); cols.append((v - f['mean']) / f['scale'])
    lr = LogisticRegression(C=0.1, max_iter=5000).fit(np.column_stack(cols), y)
    for f, w in zip(fs, lr.coef_[0]): f['weight'] = float(w)
    return {'intercept': float(lr.intercept_[0]), 'features': fs}

p = np.zeros((5, len(y)))
for i, (a, b) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=7).split(x, y)):
    p[i // 5, b] = score(fit(x.iloc[a], y[a]), x.iloc[b])
for name, fn in [('AUC', roc_auc_score), ('accuracy', lambda t, q: accuracy_score(t, q > .5)), ('Brier', brier_score_loss)]:
    v = [fn(y, q) for q in p]; print(name, round(np.mean(v), 4), round(min(v), 4), round(max(v), 4))
q = p[0]
print('base rate alive', y.mean())
band = pd.cut(q, [0, .2, .4, .6, .8, 1])
print(pd.DataFrame({'p': q, 'y': y}).groupby(band).agg(n=('y', 'size'), predicted=('p', 'mean'), actual=('y', 'mean')))
for c in ['main_problem', 'sex']:
    for v, g in d.groupby(c): print(c, v, len(g), round(roc_auc_score(y[g.index], q[g.index]), 3), round(accuracy_score(y[g.index], q[g.index] > .5), 3))
ages = pd.cut(d.age, [0, 64, 79, 200])
for v, g in d.groupby(ages): print('age', v, len(g), round(roc_auc_score(y[g.index], q[g.index]), 3))
m = fit(x, y)
json.dump(m, open('model.json', 'w'))
for f in sorted(m['features'], key=lambda f: -abs(f['weight']))[:14]: print(f['name'], round(f['weight'], 2))
html = open('page_template.html').read().replace('/*MODEL*/', json.dumps(m))
open('index.html', 'w').write(html)
