"""Fit the model on patients.csv; writes model.json and page.html.  Run: python3 train.py"""
import json, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score
from predict import NUMERIC, LOGGED, CATEGORIES, FLAGS, features, probability

d = pd.read_csv('patients.csv', dtype=str)
days = (pd.to_datetime(d.death_date) - pd.to_datetime(d.arrival_date)).dt.days
y = (~(days <= 182)).astype(int).values   # every patient has a known status at 182 days

def fit(rows, y):
    raw = pd.DataFrame([features(r) for r in rows])      # NaN = empty cell
    names = list(raw.columns)
    fill = {}
    for n in names:
        if n in NUMERIC: fill[n] = float(raw[n].median())
        elif n.startswith('lives='): fill[n] = 0.0       # empty "lives" occurs in the data
        else: fill[n] = float(raw[n].mean())
    missing = [n for n in NUMERIC if raw[n].isna().any()]
    X = raw.fillna(fill)
    for n in missing: X['empty:' + n] = raw[n].isna().astype(float)
    mean, sd = X.mean(), X.std(ddof=0).replace(0, 1)
    lr = LogisticRegression(C=0.3, max_iter=5000).fit((X - mean) / sd, y)
    weight = lr.coef_[0] / sd.values
    return {'names': names, 'fill': fill, 'missing': missing,
            'weights': dict(zip(X.columns, map(float, weight))),
            'intercept': float(lr.intercept_[0] - (weight * mean.values).sum())}

rows = d.to_dict('records')
aucs, accs = [], []
for seed in range(5):
    p = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(y, y):
        m = fit([rows[i] for i in tr], y[tr])
        p[te] = [probability(rows[i], m) for i in te]
    aucs.append(roc_auc_score(y, p)); accs.append(accuracy_score(y, p > .5))
print('cross-validation: AUC %.4f  accuracy %.4f' % (np.mean(aucs), np.mean(accs)))

model = fit(rows, y)
json.dump(model, open('model.json', 'w'), indent=1)
page = open('page_template.html').read()
page = page.replace('__MODEL__', json.dumps(model)).replace('__LOGGED__', json.dumps(LOGGED))
open('page.html', 'w').write(page)
