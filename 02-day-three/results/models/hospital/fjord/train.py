"""Train the 6-month survival model from patients.csv and check it honestly.

Writes model.pkl (used by predict.py) and prints cross-validated results and
the factors that matter most. Run once with: python3 train.py
"""
import pickle
import os
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.inspection import permutation_importance
import predict as P

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
raw = pd.read_csv(os.path.join(HERE, 'patients.csv'), parse_dates=['arrival_date', 'death_date'])
y = ((raw.death_date - raw.arrival_date).dt.days <= 182).astype(int).values   # 1 = dead within 182 days
X = P.prepare(raw)
for c in P.NUM:
    X[c] = pd.to_numeric(X[c], errors='coerce')
print('patients', len(y), 'died within 182 days', round(y.mean(), 3))

skf = StratifiedKFold(5, shuffle=True, random_state=0)
oof = np.zeros(len(y))
for tr, te in skf.split(X, y):
    m = P.build_pipeline().fit(X.iloc[tr], y[tr])
    oof[te] = m.predict_proba(X.iloc[te])[:, 1]
p_alive = 1 - oof
yal = 1 - y
print('5-fold out-of-sample: AUC %.3f  accuracy@50%% %.3f  Brier %.3f' % (
    roc_auc_score(yal, p_alive), accuracy_score(yal, p_alive >= 0.5), brier_score_loss(yal, p_alive)))
# calibration by decile
bins = pd.qcut(p_alive, 10, labels=False, duplicates='drop')
cal = pd.DataFrame({'pred': p_alive, 'obs': yal, 'bin': bins}).groupby('bin').mean()
print('calibration (pred vs observed alive, by decile):')
print(cal.round(2).to_string())

# final model on all data
model = P.build_pipeline().fit(X, y)
with open(os.path.join(HERE, 'model.pkl'), 'wb') as f:
    pickle.dump(model, f)

# which factors matter most (drop-one-column accuracy of the ranking, on all data)
rng = np.random.RandomState(0)
pi = permutation_importance(model, X, y, scoring='roc_auc', n_repeats=3, random_state=0, n_jobs=1)
imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
print('permutation importance (drop in AUC when the factor is scrambled):')
print(imp.round(4).to_string())

# direction of effect for numeric factors (per 1 standard deviation)
coef = model.named_steps['logisticregression'].coef_[0]
names = model.named_steps['columntransformer'].get_feature_names_out()
print('largest coefficients (death direction, log-odds):')
s = pd.Series(coef, index=names).sort_values()
print(s.round(3).to_string())
