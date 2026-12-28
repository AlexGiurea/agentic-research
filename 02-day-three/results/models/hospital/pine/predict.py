"""Usage: python3 predict.py new_patients.csv out.csv"""
import os, sys
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
import json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from model_core import encode, fill, features

def main(src, dst):
    M = json.load(open(os.path.join(HERE, 'model.json')))
    assert M['features'] == features()
    df = pd.read_csv(src, dtype=str, encoding='utf-8-sig', skip_blank_lines=False)
    Z = np.clip(encode(df), M['lo'], M['hi'])      # typing errors cannot go beyond values seen before
    X = fill(Z, [np.array(M[k]) for k in ('mean', 'sd', 'm', 'S')])
    p = 1 / (1 + np.exp(-(X @ np.array(M['coef']) + M['intercept'])))
    pd.DataFrame({'p_alive_6m': p}).to_csv(dst, index=False, float_format='%.6f')

if __name__ == '__main__':
    if len(sys.argv) != 3: sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
