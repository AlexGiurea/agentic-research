# Model definition shared by training (scratch/build.py) and predict.py.
import numpy as np, lightgbm as lgb
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

CAT = ['sex', 'dzgroup', 'dzclass', 'income', 'race', 'ca']
NUM = ['age', 'num.co', 'edu', 'scoma', 'aps', 'hday', 'diabetes', 'dementia',
       'meanbp', 'wblc', 'hrt', 'resp', 'temp', 'pafi', 'alb', 'bili', 'crea', 'sod',
       'ph', 'glucose', 'bun', 'urine', 'adlp', 'adls']
FEATS = CAT + NUM

def _logreg():
    ct = ColumnTransformer([
        ('n', make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler()), NUM),
        ('c', OneHotEncoder(handle_unknown='ignore', min_frequency=20), CAT)])
    return make_pipeline(ct, LogisticRegression(C=0.5, max_iter=2000))

def _gbm():
    ct = ColumnTransformer([('n', 'passthrough', NUM),
        ('c', OneHotEncoder(handle_unknown='ignore', min_frequency=20), CAT)])
    return make_pipeline(ct, lgb.LGBMClassifier(n_estimators=300, learning_rate=0.02, num_leaves=15,
        min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
        reg_lambda=5.0, n_jobs=1, verbose=-1, random_state=0))

class Ens:
    """Average of a logistic regression and a gradient-boosted model."""
    def __init__(self):
        self.a = _logreg(); self.b = _gbm()
    def fit(self, X, y):
        self.a.fit(X, y); self.b.fit(X, y); return self
    def predict_proba(self, X):
        p = (self.a.predict_proba(X)[:, 1] + self.b.predict_proba(X)[:, 1]) / 2
        return np.column_stack([1 - p, p])
