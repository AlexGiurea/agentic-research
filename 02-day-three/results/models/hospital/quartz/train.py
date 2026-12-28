import joblib, numpy as np, pandas as pd
from features import build, target
from model import fit
d = pd.read_csv('patients.csv')
joblib.dump(fit(build(d), target(d).values), 'model.joblib')
