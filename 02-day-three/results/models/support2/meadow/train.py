"""Rebuilds model.json from patients.csv:  python3 train.py"""
import json, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb, xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from features import clean, smooth_X, tree_X
warnings.filterwarnings('ignore')

def fit(raw):
    y = (raw['d.time'] >= 182).astype(int).values      # nobody was lost to follow-up before day 344
    t = raw['d.time'].values.astype(float); dead = raw.death.values
    d = clean(raw); S = smooth_X(d); T = tree_X(d).astype(np.float32)
    sc = StandardScaler().fit(S); lr = LogisticRegression(C=.01, max_iter=3000).fit(sc.transform(S), y)
    m = {'lr': {'names': list(S), 'mean': sc.mean_.tolist(), 'scale': sc.scale_.tolist(), 'coef': lr.coef_[0].tolist(), 'b': float(lr.intercept_[0])},
         'tree_names': list(T), 'gbms': []}
    g = lgb.LGBMClassifier(n_estimators=400, learning_rate=.02, num_leaves=8, min_child_samples=40, subsample=.7, subsample_freq=1,
                           colsample_bytree=.35, reg_lambda=10, n_jobs=1, verbose=-1, random_state=1).fit(T, y)
    trees = [_lgb(x['tree_structure']) for x in g.booster_.dump_model()['tree_info']]
    m['gbms'].append({'b': 0., 'k': 1., 'trees': trees})
    kw = dict(max_depth=3, min_child_weight=10, subsample=.7, colsample_bytree=.35, reg_lambda=5, n_jobs=1, random_state=1)
    x = xgb.XGBClassifier(n_estimators=450, learning_rate=.025, **kw).fit(T, y)
    trees = _xgb(x); raw_ = x.predict(T, output_margin=True)
    m['gbms'].append({'b': _offset(trees, T, raw_), 'k': 1., 'trees': trees})
    c = xgb.XGBRegressor(objective='survival:cox', n_estimators=400, learning_rate=.03, **kw).fit(T, np.where((dead == 1) & (t < 730), t, -np.minimum(t, 730)))
    trees = _xgb(c); mar = c.predict(T, output_margin=True)
    # minus log-hazard, centred on the training median, is used as a log-odds of being alive
    m['gbms'].append({'b': float(np.median(mar)) - _offset(trees, T, mar), 'k': -1., 'trees': trees})
    return m, (g, x, c, sc, lr)

def _offset(trees, T, margin):
    from scoring import _tree
    X = T.values.astype(float)[:300]
    diff = margin[:300] - sum(_tree(t, X) for t in trees)
    assert np.ptp(diff) < 1e-3, 'tree export does not match'
    return float(np.mean(diff))

def _flat(): return {'f': [], 't': [], 'l': [], 'r': [], 'd': [], 'v': []}
def _add(o, **k):
    for a in o: o[a].append(k.get(a, 0))
    return len(o['f']) - 1

def _lgb(root):
    o = _flat()
    def go(n):
        if 'split_feature' not in n:
            return _add(o, f=-1, v=n['leaf_value'])
        # LightGBM treats blanks as 0 when a column never had blanks in training
        dl = int(n['default_left']) if n['missing_type'] == 'NaN' else int(0 <= n['threshold'])
        i = _add(o, f=n['split_feature'], t=n['threshold'], d=dl)
        o['l'][i] = go(n['left_child']); o['r'][i] = go(n['right_child'])
        return i
    go(root); return o

def _xgb(model):
    df = model.get_booster().trees_to_dataframe(); names = model.get_booster().feature_names; out = []
    for _, g in df.groupby('Tree'):
        o = _flat(); ix = {k: i for i, k in enumerate(g.ID)}
        for r in g.itertuples():
            if r.Feature == 'Leaf': _add(o, f=-1, v=float(r.Gain))
            else:  # xgboost goes left on x < split; use the next float down so that "<=" is the same rule
                thr = float(np.nextafter(np.float32(r.Split), np.float32(-np.inf)))
                _add(o, f=names.index(r.Feature), t=thr, l=ix[r.Yes], r=ix[r.No], d=int(r.Missing == r.Yes))
        out.append(o)
    return out

if __name__ == '__main__':
    m, _ = fit(pd.read_csv('patients.csv'))
    json.dump(m, open('model.json', 'w'), separators=(',', ':'))
