"""Builds the model (model.joblib) and prints the honest cross-checked test results. Run: python3 train.py"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, joblib
import lightgbm as lgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from feats import tree_features, linear_features

HERE = os.path.dirname(os.path.abspath(__file__))


def fit(raw, y, seed=0):
    # a second copy with 10% of cells blanked teaches the model to cope with gaps
    holes = raw.astype(object).mask(np.random.RandomState(seed).rand(*raw.shape) < .1)
    X = pd.concat([tree_features(raw), tree_features(holes)], ignore_index=True)
    yy = np.r_[y, y]
    lin = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                        LogisticRegression(C=.02, max_iter=3000)).fit(linear_features(X), yy)
    trees = [lgb.LGBMClassifier(n_estimators=550, learning_rate=.02, num_leaves=8, min_child_samples=60,
                                subsample=.7, subsample_freq=1, colsample_bytree=.3, reg_lambda=10,
                                n_jobs=1, verbose=-1, random_state=s).fit(X, yy) for s in range(3)]
    return {'lin': lin, 'trees': trees}


def predict(model, raw):
    X = tree_features(raw)
    lo = lambda p: np.log(p / (1 - p))
    a = lo(np.clip(model['lin'].predict_proba(linear_features(X))[:, 1], 1e-4, 1 - 1e-4))
    b = np.mean([lo(t.predict_proba(X)[:, 1]) for t in model['trees']], axis=0)
    return np.clip(1 / (1 + np.exp(-(a + b) / 2)), .005, .995)


GROUPS = {'illness (diagnosis, cancer)': ['dzgroup', 'dzclass', 'ca'], 'age': ['age'], 'coma score': ['scoma'],
          'overall severity score (aps)': ['aps'], 'DNR order': ['dnr', 'dnrday'],
          'daily activities (adl)': ['adlp', 'adls', 'adlsc'], 'kidneys (crea, bun, urine)': ['crea', 'bun', 'urine'],
          'liver (bili)': ['bili'], 'albumin': ['alb'], 'vital signs': ['meanbp', 'hrt', 'resp', 'temp'],
          'lungs (pafi, ph)': ['pafi', 'ph'], 'days in hospital before': ['hday'],
          'other illnesses': ['num.co', 'diabetes', 'dementia'], 'sex': ['sex'], 'edu, income': ['edu', 'income'],
          'other blood tests': ['wblc', 'sod', 'glucose']}

if __name__ == '__main__':
    d = pd.read_csv(os.path.join(HERE, 'patients.csv'))
    y = (d['d.time'] > 182).astype(int).values   # nobody was lost to follow-up before day 344
    raw = d.drop(columns=['death', 'd.time', 'race'])
    o = np.zeros(len(y)); drop = {g: [] for g in GROUPS}
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=2024).split(raw, y):
        m = fit(raw.iloc[tr], y[tr]); T = raw.iloc[te].reset_index(drop=True); o[te] = predict(m, T)
        base = roc_auc_score(y[te], o[te])
        for g, cols in GROUPS.items():
            for s in range(3):
                Z = T.copy(); Z[cols] = T[cols].iloc[np.random.RandomState(s).permutation(len(T))].values
                drop[g].append(base - roc_auc_score(y[te], predict(m, Z)))
    r = np.random.RandomState(0); ok = (o > .5) == y
    bs = [roc_auc_score(y[i], o[i]) for i in (r.randint(0, len(y), len(y)) for _ in range(500))]
    print('AUC %.4f (%.3f-%.3f)  accuracy %.4f  Brier %.4f' % (roc_auc_score(y, o), *np.percentile(bs, [2.5, 97.5]), ok.mean(), brier_score_loss(y, o)))
    print('\nPredicted vs real'); b = np.minimum((o * 10).astype(int), 9)
    print(pd.DataFrame({'b': b, 'pred': o, 'real': y, 'right': ok}).groupby('b').agg(n=('real', 'size'), pred=('pred', 'mean'), real=('real', 'mean'), right=('right', 'mean')).round(3))
    print('\nBy group')
    for c in ['dzgroup', 'sex', 'race']:
        for v, i in d.groupby(c).indices.items():
            print('%-20s n=%d AUC %.3f acc %.3f pred %.3f real %.3f' % (v, len(i), roc_auc_score(y[i], o[i]), ok[i].mean(), o[i].mean(), y[i].mean()))
    print('\nImportance (AUC lost when shuffled)')
    print(pd.Series({g: np.mean(v) for g, v in drop.items()}).sort_values(ascending=False).round(4).to_string())
    print('\nSimple rates')
    for n, s in {'age': pd.cut(d.age, [0, 50, 65, 75, 85, 120]), 'coma': pd.cut(d.scoma, [-1, 0, 30, 60, 100]), 'aps': pd.qcut(d.aps, 4), 'bili': pd.cut(d.bili, [0, 1, 3, 10, 60]), 'crea': pd.cut(d.crea, [0, 1, 1.5, 3, 20]), 'adls': pd.cut(d.adls, [-1, 0, 2, 7])}.items():
        print(pd.DataFrame({'y': y, n: s}).groupby(n).y.agg(['mean', 'size']).round(3))
    joblib.dump(fit(raw, y), os.path.join(HERE, 'model.joblib'), compress=3)
