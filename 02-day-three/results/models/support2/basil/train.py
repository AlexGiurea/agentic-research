"""Rebuilds the model: python3 train.py        (add --test to repeat the accuracy test first)"""
import json, os, sys
import numpy as np, pandas as pd, lightgbm as lgb
from features import make, DZ, CA
HERE = os.path.dirname(os.path.abspath(__file__)); SEEDS = 3
PARAMS = dict(n_estimators=400, learning_rate=.03, num_leaves=10, min_child_samples=60, subsample=.7, subsample_freq=1,
              colsample_bytree=.35, reg_lambda=10, verbose=-1, n_jobs=1)

def blanked(X, rng):
    """A copy of the patients with some answers removed, so the model learns to cope with gaps."""
    n = len(X); share = rng.uniform(0, .9, n); M = rng.random((n, X.shape[1])) < share[:, None]
    col = {c: i for i, c in enumerate(X.columns)}
    dz = [col[c] for c in X if c.startswith('dz')]
    M[:, dz] = (rng.random(n) < .05)[:, None]
    basic = ['age', 'male', 'ca', 'num_co', 'diabetes', 'dementia', 'dnr3']
    only_basic = rng.random(n) < .3
    for c, i in col.items():
        if i in dz: continue
        M[only_basic, i] = (rng.random(only_basic.sum()) < .1) if c in basic else True
    return X.mask(pd.DataFrame(M, columns=X.columns, index=X.index))

def fit(X, y):
    out = []
    for s in range(SEEDS):
        rng = np.random.default_rng(s)
        XA = pd.concat([X, blanked(X, rng)], ignore_index=True)
        out.append(lgb.LGBMClassifier(**PARAMS, random_state=s).fit(XA, np.r_[y, y], sample_weight=np.r_[np.ones(len(X)), np.full(len(X), .5)]))
    return out
predict = lambda ms, X: np.mean([m.predict_proba(X)[:, 1] for m in ms], axis=0)

def test(d, X, y, repeats=3):
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score as A
    labs = [c for c in X if c not in ['age','male','ca','num_co','diabetes','dementia','dnr3'] and not c.startswith('dz')]
    views = {'all answers': [], 'no DNR answer': ['dnr3'], 'no APS score': ['aps'], 'no labs/vitals at all': labs}
    P = {k: np.zeros(len(y)) for k in views}; fa, fc = [], []
    for r in range(repeats):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=100+r).split(X, y):
            ms = fit(X.iloc[tr], y[tr])
            for k, c in views.items():
                Z = X.iloc[te].copy(); Z[c] = np.nan; p = predict(ms, Z); P[k][te] += p/repeats
                if k == 'all answers': fa.append(A(y[te], p)); fc.append(((p > .5) == y[te]).mean())
    print(f'single-fold auc {np.mean(fa):.4f} sd {np.std(fa):.4f}  acc {np.mean(fc):.4f} sd {np.std(fc):.4f}')
    for k, p in P.items(): print(f'{k:24s} auc {A(y,p):.4f} acc {((p>.5)==y).mean():.4f} mean {p.mean():.3f}')
    p = P['all answers']; g = pd.cut(p, np.arange(0, 1.01, .1))
    print(pd.DataFrame(dict(g=g, p=p, y=y)).groupby('g', observed=True).agg(n=('y','size'), predicted=('p','mean'), actual=('y','mean')).round(3))
    print('confusion', pd.crosstab(p > .5, y).values.tolist())
    for c in ['dzgroup', 'sex', 'race']:
        for v, i in d.groupby(c).indices.items(): print(f'{c} {v:20s} n {len(i):5d} auc {A(y[i],p[i]):.3f} acc {((p[i]>.5)==y[i]).mean():.3f} pred {p[i].mean():.3f} actual {y[i].mean():.3f}')
    # how much accuracy is lost when one answer is scrambled between patients (last fold's model)
    rng = np.random.default_rng(0); Z0 = X.iloc[te]; b = A(y[te], predict(ms, Z0)); imp = {}
    for c in [c for c in X if not c.startswith('dz')] + ['illness']:
        cc = [x for x in X if x.startswith('dz')] if c == 'illness' else [c]; v = []
        for _ in range(5): Z = Z0.copy(); Z[cc] = Z[cc].values[rng.permutation(len(Z))]; v.append(b - A(y[te], predict(ms, Z)))
        imp[c] = np.mean(v)
    print(pd.Series(imp).sort_values(ascending=False).round(4).to_string())

if __name__ == '__main__':
    d = pd.read_csv(os.path.join(HERE, 'patients.csv')); y = (d['d.time'] > 182).astype(int).values; X = make(d)
    if '--test' in sys.argv: test(d, X, y)
    ms = fit(X, y); trees = []
    def flat(t):
        N = []
        def go(n):
            i = len(N); N.append(None)
            if 'leaf_value' in n: N[i] = [-1, float(n['leaf_value'])]
            else:
                miss = {'NaN': 1, 'None': 0, 'Zero': 2}[n['missing_type']]
                l = go(n['left_child']); r = go(n['right_child'])
                N[i] = [n['split_feature'], float(n['threshold']), int(n['default_left']), miss, l, r]
            return i
        go(t); return N
    for m in ms: trees.append([flat(t['tree_structure']) for t in m.booster_.dump_model()['tree_info']])
    for i, m in enumerate(ms): m.booster_.save_model(os.path.join(HERE, f'model_{i}.txt'))
    js = json.dumps(dict(features=list(X), dz=DZ, ca=CA, models=trees), separators=(',', ':'))
    page = open(os.path.join(HERE, 'page_template.html')).read().replace('/*MODEL*/null', js)
    open(os.path.join(HERE, 'page.html'), 'w').write(page); print('saved', len(page)//1024, 'KB page')
