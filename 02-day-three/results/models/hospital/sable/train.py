"""Fit the model on patients.csv and save it to model.joblib."""
import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import features


def build():
    return make_pipeline(SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True),
                         StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))


def load():
    d = pd.read_csv('patients.csv')
    days = (pd.to_datetime(d.death_date) - pd.to_datetime(d.arrival_date)).dt.days
    return d, features(d), (~(days <= 182)).astype(int).values


if __name__ == '__main__':
    d, X, y = load()
    joblib.dump(build().fit(X, y), 'model.joblib')
