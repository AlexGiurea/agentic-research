"""Usage: python3 predict.py new_patients.csv out.csv"""
import os, sys
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np, pandas as pd, joblib
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
from model import features

def main(inp, out):
    d = pd.read_csv(inp)
    b = joblib.load(os.path.join(here, 'model.joblib'))
    if len(d):
        X = features(d)[b['columns']]
        p = np.mean([m.predict_proba(X)[:, 1] for m in b['models']], axis=0)
    else:
        p = []
    pd.DataFrame({'p_alive_6m': p}).to_csv(out, index=False)

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
