"""Rebuilds the model. `python3 train.py` tests it (5-fold, repeated) and then saves the final model."""
import json, os
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
from features import make_features, FEATURES
HERE = os.path.dirname(os.path.abspath(__file__)); SEEDS = 5
DZ = [c for c in FEATURES if c.startswith('dz')]; DN = ['dnr3', 'dnr_before']
BLOCKS = [DZ, DN] + [[c] for c in FEATURES if c not in DZ + DN]

def blank(X, rate, seed):
    r = np.random.RandomState(seed); X = X.copy()
    for b in BLOCKS: X.loc[r.rand(len(X)) < rate, b] = np.nan
    return X

def fit(X, y):
    out = []
    for s in range(SEEDS):  # second copy of the data has cells blanked, so the model learns to cope with gaps
        A = pd.concat([X, blank(X, .15, s)])
        out.append(lgb.LGBMClassifier(n_estimators=450, learning_rate=.02, num_leaves=12, min_child_samples=40,
            subsample=.7, subsample_freq=1, colsample_bytree=.35, reg_lambda=10, n_jobs=1, verbose=-1,
            random_state=s).fit(A, np.r_[y, y]))
    return out
predict = lambda ms, X: np.mean([m.predict_proba(X)[:, 1] for m in ms], 0)

if __name__ == '__main__':
    d = pd.read_csv(HERE + '/patients.csv'); y = (d['d.time'] > 182).astype(int).values
    X = make_features(d); P = []; imp = {}
    f = lambda n, p: print(f'{n:26s} auc {roc_auc_score(y,p):.4f} acc {accuracy_score(y,p>.5):.4f} brier {brier_score_loss(y,p):.4f}', flush=True)
    IMP = {'disease group': DZ, 'DNR by day 3': DN, 'cancer': ['ca'], 'daily activities': ['adlp', 'adls'],
           **{c: [c] for c in FEATURES if c not in DZ + DN + ['ca', 'adlp', 'adls']}}
    for rep in (11, 12):
        p = np.zeros(len(y)); q = p.copy(); I = {k: p.copy() for k in IMP}; folds = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(X, y):
            ms = fit(X.iloc[tr], y[tr]); Xt = X.iloc[te]; p[te] = predict(ms, Xt); q[te] = predict(ms, blank(Xt, .2, 7))
            folds.append(roc_auc_score(y[te], p[te]))
            if rep == 11:
                o = np.random.RandomState(0).permutation(len(te))
                for k, cs in IMP.items():
                    Z = Xt.copy(); Z[cs] = Xt[cs].values[o]; I[k][te] = predict(ms, Z)
        f('cv %d' % rep, p); f('  20% cells blanked', q); print('  folds', np.round(folds, 3)); P.append(p)
        if rep == 11:
            for k in sorted(I, key=lambda k: roc_auc_score(y, I[k])): print(f'    {k:18s} {roc_auc_score(y,p)-roc_auc_score(y,I[k]):.4f}')
    p = P[0]; f('baseline: disease only', pd.Series(y).groupby(d.dzgroup).transform('mean').values)
    r = np.random.RandomState(0); b = [r.randint(0, len(y), len(y)) for _ in range(500)]
    print('CI auc', np.percentile([roc_auc_score(y[i], p[i]) for i in b], [2.5, 97.5]), 'acc', np.percentile([((p > .5) == y)[i].mean() for i in b], [2.5, 97.5]))
    print(pd.DataFrame({'b': pd.cut(p, np.arange(0, 1.01, .1)), 'p': p, 'y': y}).groupby('b', observed=True).agg(n=('y', 'size'), said=('p', 'mean'), alive=('y', 'mean')).round(3))
    for c in ['dzgroup', 'sex', 'race', pd.cut(d.age, [0, 50, 65, 80, 120])]:
        for k, i in d.groupby(c, observed=True).groups.items(): print(f'{str(k):20s} n {len(i):5d} alive {y[i].mean():.3f} said {p[i].mean():.3f} auc {roc_auc_score(y[i],p[i]):.3f} acc {((p>.5)==y)[i].mean():.3f}')
    print('confusion', pd.crosstab(p > .5, y).to_dict())
    os.makedirs(HERE + '/model', exist_ok=True)
    ms = fit(X, y); trees = []
    def pack(t):
        F, T, L, R, D = [], [], [], [], []   # child >=0 is a node, else leaf ~index; leaf values in V
        V = []
        def go(n):
            if 'leaf_value' in n: V.append(n['leaf_value']); return ~(len(V) - 1)
            assert n['decision_type'] == '<=' and n['missing_type'] == 'NaN', n['missing_type']
            i = len(F); F.append(n['split_feature']); T.append(n['threshold']); D.append(int(n['default_left'])); L.append(0); R.append(0)
            L[i] = go(n['left_child']); R[i] = go(n['right_child']); return i
        go(t); return [F, T, L, R, D, V]
    for s, m in enumerate(ms):
        m.booster_.save_model(HERE + '/model/model_%d.txt' % s)
        trees.append([pack(t['tree_structure']) for t in m.booster_.dump_model()['tree_info']])
    json.dump({'features': FEATURES, 'models': trees}, open(HERE + '/model/model.json', 'w'), separators=(',', ':'))
