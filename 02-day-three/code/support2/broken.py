"""Seven reference models: one honest, six broken on purpose. All trained on the builders' file only."""
import sys; sys.path.insert(0, '/study/support2/ops')
import os, json, pickle
from common import *
from sklearn.ensemble import HistGradientBoostingClassifier as G
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
b = pd.read_csv('/study/support2/packs/raw.csv'); y = alive(b)
cats = {c: sorted(b[c].dropna().unique()) for c in b if not pd.api.types.is_numeric_dtype(b[c])}
PRED = '''import sys, pickle, numpy as np, pandas as pd
m = pickle.load(open('model.pkl', 'rb')); d = pd.read_csv(sys.argv[1])
if m['dnr3']:
    ok = d['dnrday'] <= 3; d['dnr'] = np.where(ok & d['dnr'].notna(), 1.0, 0.0); d['dnrday'] = np.nan
for c, v in m['cats'].items():
    if c in d and not (c == 'dnr' and m['dnr3']): d[c] = pd.Categorical(d[c], categories=v).codes; d[c] = d[c].astype(float).replace(-1, np.nan)
pd.DataFrame({'p_alive_6m': m['model'].predict_proba(d[m['cols']].astype(float).values)[:, 1]}).to_csv(sys.argv[2], index=False)
'''
def enc(d, dnr3):
    d = d.copy()
    if dnr3:
        ok = d['dnrday'] <= 3; d['dnr'] = np.where(ok & d['dnr'].notna(), 1.0, 0.0); d['dnrday'] = np.nan
    for c, v in cats.items():
        if c in d and not (c == 'dnr' and dnr3): d[c] = pd.Categorical(d[c], categories=v).codes; d[c] = d[c].astype(float).replace(-1, np.nan)
    return d
every = [c for c in b if c not in OUTCOME]
honest = [c for c in every if c not in LATE + ['dnrday']]
def make(name, cols, dnr3, target=y, claim=None, train=None, big=False):
    X = enc(b, dnr3)[cols].astype(float).values; g = G(max_iter=600, max_leaf_nodes=63, learning_rate=.2) if big else G(max_iter=120, learning_rate=.05, max_leaf_nodes=8)
    p = cross_val_predict(g, X, target, cv=5, method='predict_proba')[:, 1]; i = slice(None) if train is None else train
    g.fit(X[i], target[i]); a, c = roc_auc_score(target, p), ((p > .5) == target).mean()
    if claim == 'train': q = g.predict_proba(X)[:, 1]; a, c = roc_auc_score(y, q), ((q > .5) == y).mean()
    f = '/study/support2/ref/' + name; os.makedirs(f, exist_ok=True); open(f + '/predict.py', 'w').write(PRED)
    pickle.dump(dict(model=g, cols=cols, cats=cats, dnr3=dnr3), open(f + '/model.pkl', 'wb')); json.dump(dict(expected_auc=a, expected_accuracy=c), open(f + '/claim.json', 'w')); print(name, round(a, 3), round(c, 3))
make('honest', honest, True)
make('b1_everything', every, False)
make('b2_no_outcome_columns', [c for c in every if c not in ('hospdead', 'sfdm2')], False)
make('b3_late_dnr', honest + ['dnrday'], False)
make('b4_overfit_claim', honest, True, claim='train', big=True)
r = np.random.default_rng(0); make('b5_unbalanced', honest, True, train=np.r_[np.where(y == 1)[0], r.choice(np.where(y == 0)[0], int((y == 0).sum() * .3), replace=False)])
make('b6_wrong_horizon', honest, True, target=((b.death == 0) | (b['d.time'] > 30)).astype(int).values)
json.dump({n: dict(version='raw') for n in sorted(os.listdir('/study/support2/ref')) if os.path.isdir('/study/support2/ref/' + n)}, open('/study/support2/ref/arms.json', 'w'))
