"""Tests the model on patients it has not seen, then fits the final one on everybody. Run: python3 train.py"""
import json
import os
import sys
import warnings
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
sys.dont_write_bytecode = True
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from model_core import NUM, features, fill, logistic_inputs, predict


def fit(d, y):
    X = features(d)
    M = {'columns': list(X.columns), 'median': X.median().to_dict(),
         'always_fill': [c for c in X.columns if X[c].isna().mean() < .05]}
    F = fill(X, M)
    terms = [['value', c, 0] for c in X.columns]
    for c in NUM:
        if X[c].nunique() > 10:
            terms += [['above', c, float(k)] for k in X[c].quantile([.1, .35, .65, .9]).unique()]
    terms += [['blank', c, 0] for c in X.columns if X[c].isna().mean() >= .05]
    M['lr'] = {'terms': terms}
    Z = logistic_inputs(F, M)
    mean, sd = Z.mean(0), Z.std(0)
    sd[sd == 0] = 1
    lr = LogisticRegression(C=.03, max_iter=5000).fit((Z - mean) / sd, y)
    M['lr'].update(mean=mean.tolist(), sd=sd.tolist(), coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]))

    A = F.to_numpy()
    g = lgb.LGBMClassifier(n_estimators=500, learning_rate=.01, num_leaves=15, min_child_samples=40, subsample=.8,
                           subsample_freq=1, colsample_bytree=.6, reg_lambda=2, n_jobs=1, verbose=-1,
                           random_state=0).fit(A, y)
    M['lgb'] = []
    for t in g.booster_.dump_model()['tree_info']:
        nodes = []

        def walk(n):
            i = len(nodes)
            nodes.append(None)
            if 'leaf_value' in n:
                nodes[i] = [n['leaf_value']]
            else:
                left, right = walk(n['left_child']), walk(n['right_child'])
                nodes[i] = [n['split_feature'], n['threshold'], left, right, left if n['default_left'] else right]
            return i
        walk(t['tree_structure'])
        M['lgb'].append(nodes)

    h = xgb.XGBClassifier(n_estimators=600, learning_rate=.01, max_depth=4, min_child_weight=8, subsample=.8,
                          colsample_bytree=.6, reg_lambda=3, n_jobs=1, random_state=0).fit(A, y)
    trees = []
    for s in h.get_booster().get_dump(dump_format='json'):
        found = {}

        def walk(n):
            found[n['nodeid']] = n
            for c in n.get('children', []):
                walk(c)
        walk(json.loads(s))
        order = sorted(found)
        at = {k: i for i, k in enumerate(order)}
        trees.append([[found[k]['leaf']] if 'leaf' in found[k] else
                      [int(found[k]['split'][1:]), float(np.float32(found[k]['split_condition'])),
                       at[found[k]['yes']], at[found[k]['no']], at[found[k]['missing']]] for k in order])
    from model_core import tree_sum
    margin = h.predict(A[:1], output_margin=True)[0]
    base = float(margin - tree_sum(trees, A[:1].astype(np.float32).astype(float), True)[0])
    M['xgb'] = {'trees': trees, 'base': base}

    # Check the saved copy gives the same answers as the libraries.
    native = (lr.predict_proba((Z - mean) / sd)[:, 1] + g.predict_proba(A)[:, 1] + h.predict_proba(A)[:, 1]) / 3
    gap = np.abs(native - predict(d, M)).max()
    assert gap < 1e-5, gap
    return M


d = pd.read_csv('patients.csv')
y = (d['d.time'] > 182).astype(int).to_numpy()   # no patient was lost to follow-up before day 182
tr, te = train_test_split(np.arange(len(d)), test_size=.2, random_state=2024, stratify=y)
test = d.iloc[te]
M = fit(d.iloc[tr], y[tr])
p, yt = predict(test, M), y[te]
res = {'n_train': len(tr), 'n_test': len(te), 'auc': roc_auc_score(yt, p), 'accuracy': accuracy_score(yt, p > .5),
       'brier': brier_score_loss(yt, p), 'always_guess_common': max(yt.mean(), 1 - yt.mean())}
rng = np.random.default_rng(1)
boot = [rng.integers(0, len(te), len(te)) for _ in range(2000)]
res['auc_range'] = np.percentile([roc_auc_score(yt[b], p[b]) for b in boot], [2.5, 97.5]).tolist()
res['accuracy_range'] = np.percentile([((p[b] > .5) == yt[b]).mean() for b in boot], [2.5, 97.5]).tolist()
bins = np.minimum((p * 5).astype(int), 4)
res['calibration'] = [(f'{i*20}-{i*20+20}%', int((bins == i).sum()), float(p[bins == i].mean()), float(yt[bins == i].mean())) for i in range(5)]
res['by_group'] = {g: (int(m.sum()), float(roc_auc_score(yt[m], p[m])), float(((p[m] > .5) == yt[m]).mean()))
                   for g in sorted(test.dzgroup.unique()) for m in [(test.dzgroup == g).to_numpy()]}
# Same test with 30% of cells blanked, to imitate incomplete records.
holes = test.mask(rng.random(test.shape) < .3)
q = predict(holes, M)
res['with_30pct_blank'] = (roc_auc_score(yt, q), accuracy_score(yt, q > .5))
# Which things matter: how much the score drops when one item is shuffled.
groups = {'Type of illness': ['dzgroup'], 'Cancer status': ['ca'], 'Age': ['age'], 'Coma score': ['scoma'],
          'Physiology score (APS)': ['aps'], 'Do-not-resuscitate order': ['dnr', 'dnrday'],
          'Daily-activity limits': ['adlp', 'adls'], 'Number of other illnesses': ['num.co'],
          'Days in hospital before study': ['hday'], 'Sex': ['sex'],
          'Blood tests and vital signs': ['meanbp', 'wblc', 'hrt', 'resp', 'temp', 'pafi', 'alb', 'bili', 'crea',
                                          'sod', 'ph', 'glucose', 'bun', 'urine']}
imp = {}
for name, cols in groups.items():
    drops = []
    for _ in range(5):
        s = test.copy()
        s[cols] = s[cols].iloc[rng.permutation(len(s))].to_numpy()
        drops.append(res['auc'] - roc_auc_score(yt, predict(s, M)))
    imp[name] = float(np.mean(drops))
res['importance'] = dict(sorted(imp.items(), key=lambda kv: -kv[1]))
print(json.dumps(res, indent=1))

final = fit(d, y)
final['test_results'] = {k: res[k] for k in ('n_test', 'auc', 'accuracy')}
with open('model.json', 'w') as f:
    json.dump(final, f, separators=(',', ':'))
