"""python3 predict.py new_patients.csv out.csv  ->  out.csv has one column, p_alive_6m"""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(v, '1')
import sys, pickle, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from model_lib import features

def main(src, dst):
    d = pd.read_csv(src)
    if len(d):
        with open(os.path.join(HERE, 'model.pkl'), 'rb') as f: models = pickle.load(f)
        X = features(d); p = np.clip(sum(w*m.predict_proba(X)[:,1] for m, w in models), 0.001, 0.999)
    else: p = np.array([])
    pd.DataFrame({'p_alive_6m': p}).to_csv(dst, index=False)

if __name__ == '__main__':
    if len(sys.argv) != 3: sys.exit('Usage: python3 predict.py new_patients.csv out.csv')
    main(sys.argv[1], sys.argv[2])
