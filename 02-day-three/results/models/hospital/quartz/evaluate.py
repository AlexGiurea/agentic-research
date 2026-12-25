import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score
from features import build, target
from model import fit, predict
d = pd.read_csv('patients.csv'); X = build(d); y = target(d).values
rng = np.random.default_rng(0)
p = np.zeros(len(y)); blank = {0.1: p.copy(), 0.3: p.copy()}
for tr, te in StratifiedKFold(10, shuffle=True, random_state=7).split(X, y):
    m = fit(X.iloc[tr], y[tr]); p[te] = predict(m, X.iloc[te])
    for f in blank:
        blank[f][te] = predict(m, X.iloc[te].mask(rng.random((len(te), X.shape[1])) < f))
print('auc', roc_auc_score(y, p), 'acc', accuracy_score(y, p > .5), 'base', max(y.mean(), 1 - y.mean()))
for f in blank: print('blank', f, roc_auc_score(y, blank[f]), accuracy_score(y, blank[f] > .5))
b = pd.cut(p, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1])
print(pd.DataFrame({'p': p, 'y': y}).groupby(b, observed=True).agg(['mean', 'size']))
for c in ['main_problem', 'lives', 'sex', 'arrival']:
    for v, i in d.groupby(c).indices.items():
        print(c, v, len(i), round(roc_auc_score(y[i], p[i]), 3), round(accuracy_score(y[i], p[i] > .5), 3), round(y[i].mean(), 3), round(p[i].mean(), 3))
for lo, hi in [(0, 60), (60, 75), (75, 85), (85, 200)]:
    i = ((d.age >= lo) & (d.age < hi)).values
    print('age', lo, hi, i.sum(), round(roc_auc_score(y[i], p[i]), 3), round(y[i].mean(), 3), round(p[i].mean(), 3))
s = (p > .8) | (p < .2); print('sure', s.mean(), accuracy_score(y[s], p[s] > .5))
m = fit(X, y); co = m['logit'][-1].coef_[0][:X.shape[1]]
print(pd.Series(co, X.columns).sort_values(key=abs, ascending=False).head(14))
