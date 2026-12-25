"""Builds model.joblib from patients.csv. Only needed if the model is ever rebuilt."""
import joblib
import pandas as pd
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from features import make_features

d = pd.read_csv('patients.csv')
days = (pd.to_datetime(d.death_date) - pd.to_datetime(d.arrival_date)).dt.days
# Everyone without a death date was followed for at least 200 days, so the outcome is known for all.
y = (~(days <= 182)).astype(int)
X = make_features(d)
lo, hi = X.min(), X.max()
model = make_pipeline(IterativeImputer(random_state=0, max_iter=5, min_value=lo.values, max_value=hi.values),
                      StandardScaler(), LogisticRegression(alpha=10, max_iter=2000)).fit(X.values, y)
joblib.dump({'model': model, 'lo': lo, 'hi': hi, 'columns': list(X.columns)}, 'model.joblib')
