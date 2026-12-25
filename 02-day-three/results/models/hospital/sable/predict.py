"""python3 predict.py new_patients.csv out.csv"""
import os
import sys
import warnings

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'
warnings.filterwarnings('ignore')

import joblib
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import features

if len(sys.argv) != 3:
    sys.exit('usage: python3 predict.py new_patients.csv out.csv')
data = pd.read_csv(sys.argv[1], dtype=str, skip_blank_lines=False)
if len(data):
    model = joblib.load(os.path.join(HERE, 'model.joblib'))
    p = model.predict_proba(features(data))[:, 1]
else:
    p = []
pd.DataFrame({'p_alive_6m': p}).to_csv(sys.argv[2], index=False)
