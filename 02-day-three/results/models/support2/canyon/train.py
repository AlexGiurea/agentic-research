"""Rebuilds model.joblib from patients.csv. Only needed if the spreadsheet changes."""
import joblib, pandas as pd
from model_lib import Blend
d = pd.read_csv('patients.csv')
y = (d['d.time'] > 182).astype(int)              # nobody left the study before day 182, so this is known for everyone
X = d.drop(columns=['death','d.time'])           # these two are the outcome itself and are never used as inputs
joblib.dump(Blend(seeds=(1,2,3), blank_copies=1).fit(X, y), 'model.joblib', compress=3)
