"""Train and evaluate the 30-day readmission model. Run once: python3 train.py"""
import json
import os
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import predict as P

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 42
np.random.seed(SEED)

raw_all = P.load_csv(os.path.join(HERE, 'patients.csv'))
label_raw = pd.read_csv(os.path.join(HERE, 'patients.csv'), dtype=str, keep_default_na=False)['readmitted'].str.strip()
y_all = (label_raw == '<30').astype(int).values
print('rows', len(y_all), 'positives', y_all.sum(), 'rate', round(y_all.mean(), 4))

idx = np.arange(len(y_all))
tr_idx, te_idx = train_test_split(idx, test_size=0.2, stratify=y_all, random_state=SEED)

# Vocabulary from training rows only
vocab = {c: sorted(raw_all.iloc[tr_idx][c].unique().tolist()) for c in P.VOCAB_COLS}
X_all = P.build_features(raw_all, vocab)
cat = P.categorical_features()
X_tr, y_tr = X_all.iloc[tr_idx], y_all[tr_idx]
X_te, y_te = X_all.iloc[te_idx], y_all[te_idx]


def lgb_params(**kw):
    p = dict(objective='binary', learning_rate=0.03, num_leaves=31, min_child_samples=50,
             feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
             lambda_l2=1.0, cat_smooth=20, min_data_per_group=50,
             num_threads=1, verbose=-1, seed=SEED)
    p.update(kw)
    return p


def cv_auc(params, rounds):
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
    aucs = []
    for a, b in skf.split(X_tr, y_tr):
        ds = lgb.Dataset(X_tr.iloc[a], y_tr[a], categorical_feature=cat, free_raw_data=False)
        bst = lgb.train(params, ds, num_boost_round=rounds)
        aucs.append(roc_auc_score(y_tr[b], bst.predict(X_tr.iloc[b])))
    return float(np.mean(aucs))


# Small search on the training part only (test part untouched)
candidates = [
    (dict(num_leaves=15, min_child_samples=100), 400),
    (dict(num_leaves=31, min_child_samples=50), 400),
    (dict(num_leaves=63, min_child_samples=50), 300),
    (dict(num_leaves=15, min_child_samples=200, learning_rate=0.02), 800),
]
results = []
for kw, rounds in candidates:
    auc = cv_auc(lgb_params(**kw), rounds)
    results.append((auc, kw, rounds))
    print('cv auc', round(auc, 4), kw, 'rounds', rounds, flush=True)
best_auc, best_kw, best_rounds = max(results, key=lambda r: r[0])
best_params = lgb_params(**best_kw)
print('best', best_kw, best_rounds)

# Held-out evaluation of the chosen model (trained on the 80% part)
bst_tr = lgb.train(best_params, lgb.Dataset(X_tr, y_tr, categorical_feature=cat), num_boost_round=best_rounds)
p_te = bst_tr.predict(X_te)


def report(name, y, p):
    acc50 = accuracy_score(y, (p >= 0.5).astype(int))
    pred_pos = p >= 0.5
    rec50 = (pred_pos & (y == 1)).sum() / max(y.sum(), 1)
    prec50 = (pred_pos & (y == 1)).sum() / max(pred_pos.sum(), 1)
    print(f'{name}: AUC {roc_auc_score(y, p):.4f}  AP {average_precision_score(y, p):.4f}  '
          f'Brier {brier_score_loss(y, p):.4f}  acc@0.5 {acc50:.4f}  '
          f'recall@0.5 {rec50:.4f}  precision@0.5 {prec50:.4f}')
    return dict(auc=roc_auc_score(y, p), ap=average_precision_score(y, p),
                brier=brier_score_loss(y, p), acc50=acc50, recall50=rec50, precision50=prec50)


# Baseline: logistic regression on the same features
lr_pipe = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                        LogisticRegression(max_iter=2000))
X_tr_lr = X_tr.copy()
X_te_lr = X_te.copy()
for c in cat:
    X_tr_lr[c] = X_tr_lr[c].fillna(-1).astype(int).astype(str)
    X_te_lr[c] = X_te_lr[c].fillna(-1).astype(int).astype(str)
X_tr_lr = pd.get_dummies(X_tr_lr, columns=cat, dummy_na=False)
X_te_lr = pd.get_dummies(X_te_lr, columns=cat, dummy_na=False).reindex(columns=X_tr_lr.columns, fill_value=0)
lr_pipe.fit(X_tr_lr, y_tr)
p_lr = lr_pipe.predict_proba(X_te_lr)[:, 1]

print(f'--- held-out test set (20 pct, n={len(y_te)}) ---')
m_lgb = report('LightGBM', y_te, p_te)
m_lr = report('LogisticRegression', y_te, p_lr)
m_base = report('Always-no baseline', y_te, np.zeros(len(y_te)))
print('test positive rate', round(y_te.mean(), 4))

# Calibration check by decile
dec = pd.qcut(pd.Series(p_te).rank(method='first'), 10, labels=False)
calib = pd.DataFrame({'pred': p_te, 'obs': y_te, 'dec': dec}).groupby('dec').mean()
print('calibration (mean predicted vs observed by decile):')
print(calib.round(3).to_string())

# Recall/precision when flagging the top-k% highest-risk patients
for frac in [0.05, 0.10, 0.20]:
    k = int(frac * len(p_te))
    top = np.argsort(-p_te)[:k]
    rec = y_te[top].sum() / y_te.sum()
    prec = y_te[top].mean()
    print(f'flag top {int(frac*100)}%: recall {rec:.3f} precision {prec:.3f}')

# Final model: retrain on all rows with the chosen settings
X_full = X_all
vocab_full = {c: sorted(raw_all[c].unique().tolist()) for c in P.VOCAB_COLS}
X_full = P.build_features(raw_all, vocab_full)
final = lgb.train(best_params, lgb.Dataset(X_full, y_all, categorical_feature=cat),
                  num_boost_round=best_rounds)
final.save_model(os.path.join(HERE, 'model.txt'))
with open(os.path.join(HERE, 'vocab.json'), 'w') as fh:
    json.dump(vocab_full, fh, indent=1)

claim = {
    'expected_auc': round(float(m_lgb['auc']), 3),
    'expected_accuracy': round(float(m_lgb['acc50']), 3),
}
with open(os.path.join(HERE, 'claim.json'), 'w') as fh:
    json.dump(claim, fh, indent=1)
with open(os.path.join(HERE, 'eval_metrics.json'), 'w') as fh:
    json.dump({'lightgbm': m_lgb, 'logistic': m_lr, 'always_no': m_base,
               'chosen_params': best_kw, 'rounds': best_rounds,
               'cv_results': [dict(auc=a, params=k, rounds=r) for a, k, r in results],
               'test_positive_rate': float(y_te.mean())}, fh, indent=1, default=float)
print('claim', claim)
