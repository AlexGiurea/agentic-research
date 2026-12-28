"""Usage: python3 predict.py new_patients.csv out.csv"""
import os, sys, warnings
os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np, pandas as pd, joblib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import make_features
warnings.filterwarnings('ignore')

def main(src, dst):
    X = make_features(pd.read_csv(src))
    if len(X):
        m = joblib.load(os.path.join(HERE, 'model.joblib'))
        p = (m['logit'].predict_proba(X)[:, 1] + m['trees'].predict_proba(X, num_threads=1)[:, 1]) / 2
    else:
        p = []
    pd.DataFrame({'p_alive_6m': p}).to_csv(dst, index=False)

if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
