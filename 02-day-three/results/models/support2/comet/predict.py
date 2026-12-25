"""Usage: python3 predict.py new_patients.csv out.csv"""
import os
import sys
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'
import warnings
warnings.filterwarnings('ignore')
import joblib
import numpy as np
import pandas as pd
from features import build

if len(sys.argv) != 3:
    sys.exit(__doc__)
here = os.path.dirname(os.path.abspath(__file__))
table = pd.read_csv(sys.argv[1], dtype=str)
if len(table):
    F = build(table)
    models = joblib.load(os.path.join(here, 'model.joblib'))
    p = np.mean([m.predict_proba(F)[:, 1] for m in models], axis=0)
else:
    p = []
pd.DataFrame({'p_alive_6m': p}).to_csv(sys.argv[2], index=False)
