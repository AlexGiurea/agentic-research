"""Train the 30-day readmission model on patients.csv. Writes model.txt and categories.json here."""
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from predict import CAT_COLS, build_features  # noqa: E402

PARAMS = dict(objective='binary', learning_rate=0.03, num_leaves=31, min_data_in_leaf=100,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              verbose=-1, num_threads=1, seed=1)
ROUNDS = 200

raw = pd.read_csv(os.path.join(HERE, 'patients.csv'), dtype=str, keep_default_na=False)
y = (raw['readmitted'] == '<30').astype(int).values
cat_levels = {c: sorted(raw[c].str.strip().unique().tolist()) for c in CAT_COLS}
X = build_features(raw.drop(columns=['readmitted']), cat_levels)

skf = StratifiedKFold(5, shuffle=True, random_state=0)
aucs, accs, oof = [], [], np.zeros(len(y))
for tr, te in skf.split(X, y):
    m = lgb.train(PARAMS, lgb.Dataset(X.iloc[tr], y[tr]), ROUNDS)
    p = m.predict(X.iloc[te])
    oof[te] = p
    aucs.append(roc_auc_score(y[te], p))
    accs.append(accuracy_score(y[te], p >= 0.5))
print('CV AUC %.4f +- %.4f' % (np.mean(aucs), np.std(aucs)))
print('CV accuracy at 0.5 %.4f' % np.mean(accs))
print('CV share of patients with p>=0.5: %.4f' % np.mean(oof >= 0.5))
print('CV max p: %.3f, share with p>=0.2: %.4f' % (oof.max(), np.mean(oof >= 0.2)))
print('CV accuracy of always-"not back": %.4f' % (1 - y.mean()))

model = lgb.train(PARAMS, lgb.Dataset(X, y), ROUNDS)
model.save_model(os.path.join(HERE, 'model.txt'))
with open(os.path.join(HERE, 'categories.json'), 'w') as f:
    json.dump(cat_levels, f)
np.save(os.path.join(HERE, 'oof_pred.npy'), oof)
print('saved')
