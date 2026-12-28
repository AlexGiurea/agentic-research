"""Rebuilds the model from patients.csv and tests it by 10-fold cross-validation.  Usage: python3 train.py"""
import warnings
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from features import RAW, build
warnings.filterwarnings('ignore')

d = pd.read_csv('patients.csv')
y = (d['d.time'] >= 182).astype(int).values      # nobody was lost to follow-up before 182 days
rng = np.random.default_rng(5)


def blanked(p, no_dnr):
    """Copy of the data with random cells emptied, so the model learns to cope with gaps."""
    o = d.copy()
    for c in RAW:
        o[c] = o[c].astype(object).where(rng.random(len(o)) >= p, np.nan)
    if no_dnr:
        o[['dnr', 'dnrday']] = np.nan
    return build(o)


X = build(d)
AUG = [blanked(.15, True), blanked(.15, False)]


def fit(tr, seeds):
    Z = pd.concat([X.iloc[tr]] + [a.iloc[tr] for a in AUG])
    yy, w = np.tile(y[tr], 3), np.repeat([.7, .15, .15], len(tr))
    out = []
    for s in seeds:
        out.append(lgb.LGBMClassifier(n_estimators=350, learning_rate=.025, num_leaves=12, min_child_samples=40,
                                      colsample_bytree=.35, subsample=.7, subsample_freq=1, reg_lambda=10,
                                      n_jobs=1, verbose=-1, random_state=s).fit(Z, yy, sample_weight=w))
        out.append(xgb.XGBClassifier(n_estimators=350, learning_rate=.03, max_depth=4, min_child_weight=10,
                                     colsample_bytree=.35, subsample=.7, reg_lambda=10, n_jobs=1,
                                     random_state=s).fit(Z, yy, sample_weight=w))
    return out


def pred(ms, Z):
    return np.mean([m.predict_proba(Z)[:, 1] for m in ms], axis=0)


GROUPS = {'main illness': ['dzgroup', 'dzclass'], 'cancer status': ['ca__'], 'age': ['age'], 'coma score': ['scoma'],
          'overall sickness score (aps)': ['aps'], 'DNR by day 3': ['dnr_by_day3'], 'daily living': ['adl'],
          'vital signs': ['meanbp', 'hrt', 'resp', 'temp'], 'blood/lab tests + lungs': ['wblc', 'pafi', 'alb', 'bili', 'crea', 'sod', 'ph', 'glucose', 'bun', 'urine'],
          'days in hospital before': ['hday'], 'other illnesses': ['num.co', 'diabetes', 'dementia'], 'sex+education': ['sex', 'edu']}

if __name__ == '__main__':
    p = np.zeros(len(y)); aucs = []; drop = {g: [] for g in GROUPS}
    for tr, te in StratifiedKFold(10, shuffle=True, random_state=77).split(X, y):
        ms = fit(tr, [1]); p[te] = pred(ms, X.iloc[te]); aucs.append(roc_auc_score(y[te], p[te]))
        for g, pre in GROUPS.items():
            Z = X.iloc[te].copy(); cols = [c for c in Z if c.startswith(tuple(pre))]
            Z[cols] = Z[cols].values[rng.permutation(len(Z))]
            drop[g].append(aucs[-1] - roc_auc_score(y[te], pred(ms, Z)))
    acc = (p > .5) == y
    print('AUC %.4f (fold sd %.3f)  accuracy %.4f  Brier %.4f  base %.3f' % (roc_auc_score(y, p), np.std(aucs), acc.mean(), brier_score_loss(y, p), y.mean()))
    t = pd.DataFrame({'p': p, 'y': y, 'ok': acc, 'dz': d.dzgroup})
    print(t.groupby(pd.cut(t.p, np.arange(0, 1.01, .1))).agg(n=('y', 'size'), said=('p', 'mean'), alive=('y', 'mean')).round(3))
    print(t.groupby('dz').apply(lambda g: pd.Series({'n': len(g), 'auc': roc_auc_score(g.y, g.p), 'acc': g.ok.mean(), 'said': g.p.mean(), 'alive': g.y.mean()})).round(3))
    for c in ['sex', 'race']: print(t.groupby(d[c]).apply(lambda g: pd.Series({'n': len(g), 'auc': roc_auc_score(g.y, g.p), 'said': g.p.mean(), 'alive': g.y.mean()})).round(3))
    c = (t.p < .2) | (t.p > .8); print('confident share', c.mean(), 'acc', t.ok[c].mean(), 'middle acc', t.ok[(t.p > .4) & (t.p < .6)].mean(), ((t.p > .4) & (t.p < .6)).mean())
    print(pd.Series({g: np.mean(v) for g, v in drop.items()}).sort_values(ascending=False).round(4))
    joblib.dump({'models': fit(np.arange(len(y)), [1, 2, 3]), 'columns': list(X.columns)}, 'model.joblib', compress=3)
