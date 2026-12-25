"""Rebuilds model.joblib from patients.csv (only needed if the data changes): python3 train.py"""
import joblib
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from features import build


def make_model(C=0.03):
    return make_pipeline(StandardScaler(), IterativeImputer(max_iter=5, random_state=0),
                         LogisticRegression(C=C, max_iter=2000))


def load():
    d = pd.read_csv("patients.csv")
    days = (pd.to_datetime(d.death_date) - pd.to_datetime(d.arrival_date)).dt.days
    # Everyone without a death date was followed for at least 182 days, so the outcome is known for all.
    return d, build(d), np.where(days <= 182, 0, 1)


if __name__ == "__main__":
    d, X, y = load()
    joblib.dump({"model": make_model().fit(X, y), "low": X.min(), "high": X.max(),
                 "columns": list(X.columns)}, "model.joblib")
    print("saved", X.shape)
