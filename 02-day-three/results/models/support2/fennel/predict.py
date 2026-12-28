"""Predicts the chance that a patient is alive 6 months (182 days) after study entry.

Usage: python3 predict.py new_patients.csv out.csv

The model is trained at run time from patients.csv in this folder (about 5 seconds on one core).
Only information known when the patient enters the study is used. Outcome and
after-admission columns (death, hospdead, slos, d.time, charges, totcst, totmcst,
avtisst, dnrday, sfdm2) are deliberately not used, because they would not be known
for a new patient or they reveal the outcome.
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
CAT = ['sex', 'dzgroup', 'dzclass', 'income', 'race', 'ca', 'dnr']
NUM = ['age', 'num.co', 'edu', 'scoma', 'aps', 'hday', 'diabetes', 'dementia', 'meanbp', 'wblc', 'hrt',
       'resp', 'temp', 'pafi', 'alb', 'bili', 'crea', 'sod', 'ph', 'glucose', 'bun', 'urine', 'adlp',
       'adls', 'adlsc']
FEATURES = CAT + NUM
HORIZON_DAYS = 182


def load_features(df):
    X = pd.DataFrame(index=df.index)
    for c in NUM:
        X[c] = pd.to_numeric(df[c], errors='coerce') if c in df else np.nan
    for c in CAT:
        X[c] = df[c].astype('object') if c in df else pd.Series('missing', index=df.index, dtype='object')
    return X


def make_labels(df):
    # alive at 182 days: not (died and died within 182 days).
    # Every censored patient in this file has follow-up >= 182 days, so no rows are dropped.
    died_early = (pd.to_numeric(df['death'], errors='coerce') == 1) & \
                 (pd.to_numeric(df['d.time'], errors='coerce') <= HORIZON_DAYS)
    return (~died_early).astype(int)


class Model:
    def __init__(self, train_df):
        X = load_features(train_df)
        y = make_labels(train_df)
        self.cat_levels = {c: sorted(X[c].dropna().astype(str).unique()) for c in CAT}
        self.logit = make_pipeline(
            ColumnTransformer([
                ('n', make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler()), NUM),
                ('c', make_pipeline(SimpleImputer(strategy='constant', fill_value='missing'),
                                    OneHotEncoder(handle_unknown='ignore')), CAT),
            ]),
            LogisticRegression(C=0.5, max_iter=2000))
        self.logit.fit(X, y)
        self.gbm = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.02, num_leaves=15,
                                      min_child_samples=40, subsample=0.8, subsample_freq=1,
                                      colsample_bytree=0.7, reg_lambda=2.0, n_jobs=1, verbose=-1,
                                      random_state=0)
        self.gbm.fit(self._for_gbm(X), y)

    def _for_gbm(self, X):
        Xg = X.copy()
        for c in CAT:
            Xg[c] = pd.Categorical(Xg[c].astype(str).where(Xg[c].notna(), None), categories=self.cat_levels[c])
        return Xg

    def predict(self, df):
        X = load_features(df)
        p_logit = self.logit.predict_proba(X)[:, 1]
        p_gbm = self.gbm.predict_proba(self._for_gbm(X))[:, 1]
        return np.clip((p_logit + p_gbm) / 2.0, 0.0, 1.0)


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 predict.py new_patients.csv out.csv")
    new_path, out_path = sys.argv[1], sys.argv[2]
    train = pd.read_csv(os.path.join(HERE, 'patients.csv'), dtype=str, keep_default_na=True)
    new = pd.read_csv(new_path, dtype=str, keep_default_na=True)
    model = Model(train)
    p = model.predict(new)
    pd.DataFrame({'p_alive_6m': np.round(p, 4)}).to_csv(out_path, index=False)


if __name__ == '__main__':
    main()
