"""Rebuilds model.json from patients.csv and prints the accuracy tests."""
import json, sys, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
import predict as P
warnings.filterwarnings('ignore')

SEEDS = 3
PAR = dict(n_estimators=300, learning_rate=.025, num_leaves=12, min_child_samples=50, subsample=.7, subsample_freq=1,
           colsample_bytree=.3, reg_lambda=10, verbose=-1, n_jobs=1)

def fit(X, y):
    med = X.median().to_dict(); X = P.fill(X, med)
    sp = {}
    for c in X:
        if X[c].nunique() > 8:
            lo, hi = np.nanpercentile(X[c], [.5, 99.5]); w = X[c].fillna(med[c]).clip(lo, hi)
            if c in P.LOGGED: w = np.log(w + P.LOGGED[c])
            k = np.unique(np.percentile(w, [5, 35, 65, 95])).tolist()
            sp[c] = dict(lo=float(lo), hi=float(hi), k=k)
    prep = dict(med=med, spline=sp)
    Z = P.linear_inputs(X, prep).values; mu = Z.mean(0); sd = Z.std(0); sd[sd == 0] = 1
    lr = LogisticRegression(C=.01, max_iter=1000).fit((Z - mu) / sd, y)
    b = lr.coef_[0] / sd; trees = []
    for s in range(SEEDS):
        g = lgb.LGBMClassifier(**PAR, random_state=s).fit(X.values, y)
        for t in g.booster_.dump_model()['tree_info']:
            o = dict(f=[], t=[], l=[], r=[], n=[], v=[])
            def walk(n):
                if 'leaf_value' in n:
                    o['v'].append(n['leaf_value']); return -len(o['v'])
                i = len(o['f'])
                assert n['decision_type'] == '<='
                o['f'].append(n['split_feature']); o['t'].append(n['threshold']); o['n'].append(int(n['default_left']))
                o['l'].append(0); o['r'].append(0)
                o['l'][i] = walk(n['left_child']); o['r'][i] = walk(n['right_child']); return i
            walk(t['tree_structure']); trees.append(o)
    m = dict(cols=list(X), prep=prep, b0=float(lr.intercept_[0] - b @ mu), b=b.tolist(), trees=trees, n_seeds=SEEDS)
    if not hasattr(fit, 'checked'):   # our tree reader must agree with lightgbm
        a = P.tree_scores(X.values, trees[-PAR['n_estimators']:]); q = g.predict_proba(X.values, raw_score=True)
        assert abs(a - q).max() < 1e-6; fit.checked = 1
    return m

def show(n, y, p):
    print(f'{n}: AUC {roc_auc_score(y,p):.4f}  accuracy {((p>=.5)==y).mean():.4f}  Brier {brier_score_loss(y,p):.4f}  mean p {p.mean():.3f} vs {y.mean():.3f}', flush=True)

if __name__ == '__main__':
    d = pd.read_csv('patients.csv'); y = (d['d.time'] > 182).astype(int).values; X = P.features(d)
    dev, ho = train_test_split(np.arange(len(d)), test_size=.2, random_state=7, stratify=y)
    p = P.score(X.iloc[ho], fit(X.iloc[dev], y[dev])); show('held-out 20% (never used while designing)', y[ho], p)
    R = []
    for r in range(2):
        o = np.zeros(len(d))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=50 + r).split(X, y): o[b] = P.score(X.iloc[b], fit(X.iloc[a], y[a]))
        show(f'5-fold cross-validation, run {r+1}', y, o); R.append(o)
    np.save('cv_predictions.npy', np.array(R))
    json.dump(fit(X, y), open('model.json', 'w'), separators=(',', ':'))
