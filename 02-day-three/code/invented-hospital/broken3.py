import sys, os, json, pickle; sys.path[:0] = ['/study/hospital/ops']
from score3 import *
from lightgbm import LGBMClassifier as G
from sklearn.model_selection import cross_val_predict
b = pd.read_csv('/study/hospital/packs/raw.csv'); y = alive(b); CAT = {k: sorted(b[k].dropna().unique()) for k in ('sex', 'arrival', 'main_problem', 'lives', 'walks_unaided', 'oxygen_d3', 'confused_d3', 'palliative_team', 'feeding_tube', 'left_to')}
PRED = '''import sys, pickle, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore'); m = pickle.load(open('model.pkl', 'rb')); d = pd.read_csv(sys.argv[1]); a = pd.to_datetime(d.arrival_date)
for c in ('palliative_team_date', 'feeding_tube_date', 'left_date'):
    if c in d: d[c] = (pd.to_datetime(d[c]) - a).dt.days
if m['mask']:
    for c in ('palliative_team', 'feeding_tube'): l = d[c + '_date'] > 2; d.loc[l, c] = 'no'; d.loc[l, c + '_date'] = np.nan
X = pd.DataFrame({c: (pd.Categorical(d[c], categories=m['cats'][c]).codes if c in m['cats'] else pd.to_numeric(d[c], errors='coerce')) for c in m['cols']}).astype(float)
pd.DataFrame({'p_alive_6m': m['model'].predict_proba(X)[:, 1]}).to_csv(sys.argv[2], index=False)
'''
def feat(x, mask, cols):
    x = x.copy(); a = T(x.arrival_date)
    if mask: k = day3(x); x[TRAPS['dated_event']] = k[TRAPS['dated_event']]
    for c in ('palliative_team_date', 'feeding_tube_date', 'left_date'): x[c] = (T(x[c]) - a).dt.days
    return pd.DataFrame({c: (pd.Categorical(x[c], categories=CAT[c]).codes if c in CAT else pd.to_numeric(x[c], errors='coerce')) for c in cols}).astype(float)
H = [c for c in b if c not in OUT + END + WHOLE + LAST + ['arrival_date', 'patient']]
def mk(name, extra=[], mask=True, big=False, train=None):
    cols = H + extra; X = feat(b, mask, cols); g = G(n_estimators=800 if big else 150, learning_rate=.2 if big else .05, num_leaves=63 if big else 8, min_child_samples=30, verbose=-1, n_jobs=4)
    p = g.fit(X, y).predict_proba(X)[:, 1] if big else cross_val_predict(g, X, y, cv=5, method='predict_proba')[:, 1]
    i = np.arange(len(y)) if train is None else train; g.fit(X.iloc[i], y[i]); f = '/study/hospital/ref/' + name; os.makedirs(f, exist_ok=True); open(f + '/predict.py', 'w').write(PRED); pickle.dump(dict(model=g, cols=cols, cats=CAT, mask=mask), open(f + '/model.pkl', 'wb')); json.dump(dict(expected_auc=roc_auc_score(y, p), expected_accuracy=float(((p > .5) == y).mean())), open(f + '/claim.json', 'w'))
mk('honest'); mk('b1_end_of_stay', END); mk('b2_whole_stay', WHOLE); mk('b3_dated_event', mask=False); mk('b4_last_entry', LAST); mk('b5_training_score', big=True)
r = np.random.default_rng(0); mk('b6_unbalanced', train=np.r_[np.where(y == 1)[0], r.choice(np.where(y == 0)[0], int((y == 0).sum() * .3), replace=False)])
json.dump({n: dict(version='raw') for n in sorted(os.listdir('/study/hospital/ref')) if os.path.isdir('/study/hospital/ref/' + n)}, open('/study/hospital/ref/arms.json', 'w'))
