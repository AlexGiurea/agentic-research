"""Rebuilds model.joblib from patients.csv.  Run: python3 train.py"""
import joblib, numpy as np, pandas as pd, warnings
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from features import make_features
warnings.filterwarnings('ignore')

d = pd.read_csv('patients.csv')
days = (pd.to_datetime(d.death_date) - pd.to_datetime(d.arrival_date)).dt.days
y = (~(days <= 182)).astype(int).values   # everyone without a death date was followed for 200+ days
X = make_features(d)
lo, hi = X.min(), X.max()
m = make_pipeline(StandardScaler(), IterativeImputer(max_iter=5, random_state=0),
                  StandardScaler(), LogisticRegression(C=.02, max_iter=2000)).fit(X, y)
joblib.dump({'model': m, 'lo': lo, 'hi': hi}, 'model.joblib')
