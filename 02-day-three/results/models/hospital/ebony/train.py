"""Fit the model, test it, and write model.json and patient_page.html.  python3 train.py"""
import json, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
from feats import features, CAT
from model import design

d = pd.read_csv('patients.csv').sort_values('arrival_date', kind='stable').reset_index(drop=True)
X = features(d)
a = pd.to_datetime(d.arrival_date)
days = (pd.to_datetime(d.death_date) - a).dt.days
follow = (pd.to_datetime(d.last_news_date) - a).dt.days
assert not (d.death_date.isna() & (follow < 182)).any(), 'some patients have unknown six-month status'
y = (~(days <= 182)).astype(int).values

def fit(idx):
    T = X.iloc[idx]
    onehot = [c for c in X if '=' in c]
    fill = T.median(); fill[onehot] = T[onehot].mean()
    flags = ['nutrition_score', 'albumin_d3', 'lactate_d3', 'crp_d3', 'home_medicines', 'lives=alone']
    m = dict(columns=list(X), fill=fill.tolist(), flags=flags)
    n = len(X.columns) + len(flags)
    m.update(mean=[0]*n, scale=[1]*n)
    A = np.hstack([T.fillna(fill).to_numpy(), T[flags].isna().to_numpy(float)])
    sd = A.std(0); sd[sd == 0] = 1
    m.update(mean=A.mean(0).tolist(), scale=sd.tolist())
    lr = LogisticRegression(C=0.03, max_iter=5000).fit((A - A.mean(0)) / sd, y[idx])
    m.update(coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]))
    return m

def prob(idx, m):
    z = design(X.iloc[idx], m) @ np.array(m['coef']) + m['intercept']
    return 1 / (1 + np.exp(-z))

def show(name, yy, p):
    r = dict(n=len(yy), auc=roc_auc_score(yy, p) if len(set(yy)) > 1 else None,
             accuracy=accuracy_score(yy, p >= .5), brier=brier_score_loss(yy, p))
    print(name, {k: round(float(v), 4) for k, v in r.items()})

P = np.zeros((5, len(y)))
for s in range(5):
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        P[s, te] = prob(te, fit(tr))
    show(f'cross-validation repeat {s}', y, P[s])
p = P.mean(0)
show('ALL', y, p)
n = int(.8 * len(y))
pl = prob(np.arange(n, len(y)), fit(np.arange(n)))
show('LATER 20%', y[n:], pl)
print('later period starts', d.arrival_date.iloc[n], 'base rate', y.mean(), 'guess-everyone accuracy', max(y.mean(), 1 - y.mean()))
print('\ncalibration (predicted band, patients, mean predicted, actually alive)')
for lo in np.arange(0, 1, .1):
    k = (p >= lo) & (p < lo + .1)
    print(f'{lo:.1f}-{lo+.1:.1f} {k.sum():5d} {p[k].mean():.3f} {y[k].mean():.3f}')
print()
for c in ['main_problem', 'lives', 'palliative_team', 'sex']:
    for v in d[c].dropna().unique():
        k = (d[c] == v).values
        show(f'{c}={v} alive={y[k].mean():.2f} pred={p[k].mean():.2f}', y[k], p[k])
for lo, hi in [(0, 60), (60, 70), (70, 80), (80, 200)]:
    k = ((d.age >= lo) & (d.age < hi)).values
    show(f'age {lo}-{hi}', y[k], p[k])

m = fit(np.arange(len(y)))
json.dump(m, open('model.json', 'w'))

# the page
raw = [c for c in d.columns if c in CAT]
from feats import NUM
stats = {c: [float(d[c].quantile(q)) for q in (.05, .95)] + [float(d[c].min()), float(d[c].max())] for c in NUM}
html = open('page_template.html').read().replace('__DATA__', json.dumps(dict(model=m, cat=CAT, stats=stats)))
open('patient_page.html', 'w').write(html)
