"""Fits the model on patients.csv, tests it, and writes model.json and predict.html."""
import json
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from features import build, CATEGORIES, LOGGED


def model():
    return make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(),
                         LogisticRegression(C=0.03, max_iter=5000))


d = pd.read_csv('patients.csv')
X = build(d)
arrived = pd.to_datetime(d.arrival_date)
died_after = (pd.to_datetime(d.death_date) - arrived).dt.days
follow = (pd.to_datetime(d.last_news_date) - arrived).dt.days
assert not (d.death_date.isna() & (follow < 182)).any(), 'some patients have unknown six-month status'
y = (~(died_after <= 182)).astype(int).to_numpy()


def score(t, p):
    return (f'AUC {roc_auc_score(t, p):.3f}  accuracy {accuracy_score(t, p > 0.5):.3f}  '
            f'Brier {brier_score_loss(t, p):.3f}  n={len(t)}')


oof = np.zeros(len(y))
for tr, te in StratifiedKFold(10, shuffle=True, random_state=7).split(X, y):
    oof[te] = model().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
print('share alive', y.mean())
print('10-fold', score(y, oof))
late = (arrived >= '2023-01-01').to_numpy()
p = model().fit(X[~late], y[~late]).predict_proba(X[late])[:, 1]
print('trained 2021-22, tested 2023-24', score(y[late], p))

print('calibration: band, n, mean predicted, actually alive')
for lo in np.arange(0, 1, 0.1):
    m = (oof >= lo) & (oof < lo + 0.1)
    if m.any():
        print(f'{lo:.1f}', m.sum(), round(oof[m].mean(), 3), round(y[m].mean(), 3))
print('confident (<0.2 or >0.8): share', ((oof < .2) | (oof > .8)).mean(),
      'accuracy', ((oof > .5) == y)[(oof < .2) | (oof > .8)].mean())
print('middle (0.35-0.65): share', ((oof > .35) & (oof < .65)).mean(),
      'accuracy', ((oof > .5) == y)[(oof > .35) & (oof < .65)].mean())
print('died but predicted >0.8:', ((oof > .8) & (y == 0)).sum(), 'of', (oof > .8).sum())
for c in ['main_problem', 'sex', 'arrival']:
    for g in sorted(d[c].unique()):
        m = (d[c] == g).to_numpy()
        print(c, g, score(y[m], oof[m]), f'predicted {oof[m].mean():.3f} actual {y[m].mean():.3f}')
m = (d.age >= 85).to_numpy()
print('age 85+', score(y[m], oof[m]), oof[m].mean(), y[m].mean())

final = model().fit(X, y)
imp, sc, lr = final[0], final[1], final[2]
params = {'features': list(X.columns), 'median': imp.statistics_.tolist(),
          'indicator': imp.indicator_.features_.tolist(), 'mean': sc.mean_.tolist(), 'scale': sc.scale_.tolist(),
          'coef': lr.coef_[0].tolist(), 'intercept': float(lr.intercept_[0])}
json.dump(params, open('model.json', 'w'))
page = open('page_template.html').read()
page = page.replace('__MODEL__', json.dumps(params)).replace('__CATEGORIES__', json.dumps(CATEGORIES))
page = page.replace('__LOGGED__', json.dumps(LOGGED))
open('predict.html', 'w').write(page)
names = list(X.columns) + [X.columns[i] + ' (empty)' for i in params['indicator']]
print('strongest:', [(names[i], round(params['coef'][i], 2)) for i in np.argsort(-np.abs(params['coef']))[:14]])
