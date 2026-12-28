"""Builds model.joblib (used by predict.py) from patients.csv.  Run: python3 train.py"""
import warnings, numpy as np, pandas as pd, joblib, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from features import make_features, target, COLUMNS
warnings.filterwarnings('ignore')

BASIC = ['age','sex','dzgroup','ca','num.co','diabetes','dementia']

def blank(A, columns):
    A = A.copy(); A.loc[:, columns] = np.nan; return A

def augment(X, y, seed):
    """Adds low-weight copies with cells blanked, so a half-filled form still gives a sensible number."""
    rng = np.random.default_rng(seed)
    groups = {}
    for c in X.columns: groups.setdefault(c.split('=')[0], []).append(c)
    half = X.copy()
    for cols in groups.values():
        half.loc[rng.random(len(X)) < 0.5, cols] = np.nan
    basic = blank(X, [c for c in X.columns if c.split('=')[0] not in BASIC])
    w = np.r_[np.ones(len(X)), np.full(2*len(X), 0.15)]
    return pd.concat([X, half, basic]), np.concatenate([y, y, y]), w

def fit(X, y, seed=0):
    A, t, w = augment(X, y, seed)
    logit = make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(),
                          LogisticRegression(C=0.1, max_iter=5000))
    logit.fit(A, t, logisticregression__sample_weight=w)
    trees = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.01, num_leaves=15, min_child_samples=40,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=2,
                               n_jobs=1, random_state=0, deterministic=True, force_row_wise=True, verbose=-1)
    trees.fit(A, t, sample_weight=w)
    return logit, trees

def predict(models, X):
    return np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)

if __name__ == '__main__':
    d = pd.read_csv('patients.csv')
    logit, trees = fit(make_features(d), target(d))
    joblib.dump({'logit': logit, 'trees': trees}, 'model.joblib', compress=3)
    print('saved model.joblib from', len(d), 'patients')
