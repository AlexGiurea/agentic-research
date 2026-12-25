"""Tests the model honestly, then fits it on every patient and saves model.joblib."""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'
import warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, joblib
import lightgbm as lgb, xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
from features import build


def models():
    return [
        make_pipeline(SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True), StandardScaler(),
                      LogisticRegression(C=0.1, max_iter=5000)),
        xgb.XGBClassifier(n_estimators=600, learning_rate=0.01, max_depth=4, min_child_weight=10, subsample=0.8,
                          colsample_bytree=0.6, reg_lambda=5, n_jobs=1),
        lgb.LGBMClassifier(n_estimators=500, learning_rate=0.01, num_leaves=15, min_child_samples=40, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.6, reg_lambda=5, n_jobs=1, verbose=-1),
        make_pipeline(SimpleImputer(strategy='constant', fill_value=-999, keep_empty_features=True),
                      RandomForestClassifier(500, min_samples_leaf=6, max_features=0.15, n_jobs=1, random_state=0)),
        make_pipeline(SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True), StandardScaler(),
                      SVC(C=0.6, gamma=0.008, probability=True, random_state=0)),
    ]


def predict(fitted, F):
    return np.mean([m.predict_proba(F)[:, 1] for m in fitted], axis=0)


d = pd.read_csv('patients.csv')
y = (d['d.time'] > 182).astype(int).values
F = build(d)

# Test on patients the model has not seen (fresh split, not used while choosing the method).
p = np.zeros(len(y))
for tr, te in StratifiedKFold(10, shuffle=True, random_state=2024).split(F, y):
    p[te] = predict([m.fit(F[tr], y[tr]) for m in models()], F[te])
print('AUC', roc_auc_score(y, p), 'accuracy', accuracy_score(y, p > .5), 'brier', brier_score_loss(y, p))
print('always-guess-alive accuracy', y.mean())
bins = pd.cut(p, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1])
print(pd.DataFrame({'p': p, 'y': y}).groupby(bins, observed=True).agg(n=('y', 'size'), said=('p', 'mean'), happened=('y', 'mean')))
sure = (p < .2) | (p > .8)
print('share sure', sure.mean(), 'acc when sure', ((p > .5) == y)[sure].mean(), 'acc in 35-65', ((p > .5) == y)[(p > .35) & (p < .65)].mean(), ((p > .35) & (p < .65)).mean())
for g in d.dzgroup.unique():
    k = (d.dzgroup == g).values
    print(f'{g:20s} n={k.sum()} alive={y[k].mean():.2f} acc={((p > .5) == y)[k].mean():.2f} auc={roc_auc_score(y[k], p[k]):.2f}')

# What matters most: shuffle a group of columns for unseen patients and see how much the ranking gets worse.
tr, te = next(StratifiedKFold(5, shuffle=True, random_state=7).split(F, y))
fitted = [m.fit(F[tr], y[tr]) for m in models()]
base = roc_auc_score(y[te], predict(fitted, F[te]))
groups = {'illness type / cancer': ['dzgroup', 'dzclass', 'ca'], 'age': ['age'], 'severity score (aps)': ['aps'],
          'coma score': ['scoma'], 'daily-activity ability': ['adlsc', 'adls', 'adlp'], 'do-not-resuscitate order': ['dnr', 'dnrday'],
          'blood tests': ['wblc', 'alb', 'bili', 'crea', 'sod', 'ph', 'glucose', 'bun', 'pafi'],
          'vital signs and urine': ['meanbp', 'hrt', 'resp', 'temp', 'urine'], 'other illnesses': ['num.co', 'diabetes', 'dementia'],
          'days in hospital before study': ['hday'], 'sex, race, income, schooling': ['sex', 'race', 'income', 'edu']}
rng = np.random.default_rng(0)
for name, cols in groups.items():
    drops = []
    for _ in range(3):
        s = d.iloc[te].copy()
        s[cols] = s[cols].iloc[rng.permutation(len(s))].values
        drops.append(base - roc_auc_score(y[te], predict(fitted, build(s))))
    print(f'importance {name:32s} {np.mean(drops):.4f}')

joblib.dump([m.fit(F, y) for m in models()], 'model.joblib', compress=3)
