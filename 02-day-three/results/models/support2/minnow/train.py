import joblib, pandas as pd
from model import Ensemble, features
d = pd.read_csv('patients.csv')
m = Ensemble().fit(features(d), d['d.time'].values, d['death'].values)
joblib.dump(m, 'model.joblib', compress=3)
