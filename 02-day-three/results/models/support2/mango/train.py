"""Rebuilds the model:  python3 train.py  (writes model.joblib)"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import warnings
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from xgboost import XGBClassifier
from features import make_features

warnings.filterwarnings('ignore')


def is_flag(c):
    return '=' in c or c in ('diabetes', 'dementia', 'dnr_by_day3')


def make_models(cols, seeds=(0, 1, 2)):
    cont = [c for c in cols if not is_flag(c)]
    flags = [c for c in cols if is_flag(c)]
    lr = make_pipeline(ColumnTransformer([
        ('curves', make_pipeline(StandardScaler(), SplineTransformer(
            n_knots=5, knots='quantile', extrapolation='linear'), StandardScaler()), cont),
        ('flags', 'passthrough', flags)]), LogisticRegression(C=.03, max_iter=2000))
    models = [(lr, 1 / 3)]
    for s in seeds:
        models.append((LGBMClassifier(
            n_estimators=350, learning_rate=.02, num_leaves=8, min_child_samples=30,
            subsample=.7, subsample_freq=1, colsample_bytree=.4, reg_lambda=5,
            n_jobs=1, verbose=-1, random_state=s), 1 / 3 / len(seeds)))
        models.append((XGBClassifier(
            n_estimators=400, learning_rate=.025, max_depth=3, min_child_weight=10,
            subsample=.7, colsample_bytree=.4, reg_lambda=5, n_jobs=1,
            random_state=s), 1 / 3 / len(seeds)))
    return models


def fit(df, y, seeds=(0, 1, 2)):
    X = make_features(df)
    # blanks become the typical value, so a blank by itself says nothing
    fill = X.median()
    X = X.fillna(fill)
    return {'fill': fill, 'models': [(m.fit(X, y), w) for m, w in make_models(X.columns, seeds)]}


def predict(model, df):
    X = make_features(df)[list(model['fill'].index)].fillna(model['fill'])
    return sum(w * m.predict_proba(X)[:, 1] for m, w in model['models'])


def target(df):
    # nobody alive was followed for under 182 days, so this is known for everyone
    return (df['d.time'] > 182).astype(int).values


if __name__ == '__main__':
    df = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'patients.csv'))
    joblib.dump(fit(df, target(df)), 'model.joblib', compress=3)
