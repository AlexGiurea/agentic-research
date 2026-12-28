"""Fits the final model on all patients; writes model.json and page.html."""
import warnings; warnings.filterwarnings('ignore')
import json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from model_core import *
d = pd.read_csv('patients.csv', dtype=str)
a = pd.to_datetime(d.arrival_date)
y = (~((pd.to_datetime(d.death_date) - a).dt.days <= 182)).astype(int).to_numpy()
Z = encode(d); g = fit_gaussian(Z)
m = LogisticRegression(C=.03, max_iter=5000).fit(fill(Z, g), y)
rng = {c: [float(f(pd.to_numeric(d[c]).dropna())) for f in (np.min, lambda x: np.quantile(x, .05), lambda x: np.quantile(x, .95), np.max)] for c in NUM}
M = dict(features=features(), mean=g[0].tolist(), sd=g[1].tolist(), m=g[2].tolist(), S=g[3].tolist(),
         lo=np.nanmin(Z, 0).tolist(), hi=np.nanmax(Z, 0).tolist(),
         coef=m.coef_[0].tolist(), intercept=float(m.intercept_[0]), ranges=rng, log=LOG, num=NUM, cat=CAT)
json.dump(M, open('model.json', 'w'))
open('page.html', 'w').write(open('page_template.html').read().replace('__MODEL__', json.dumps(M)))
print(pd.Series(M['coef'], M['features']).sort_values().round(2).to_string())
