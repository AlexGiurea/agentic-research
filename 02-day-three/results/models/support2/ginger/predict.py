"""Usage: python3 predict.py new_patients.csv out.csv"""
import os, sys
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v] = '1'
import warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd, joblib
from features import make_X
from train import predict

def main(src, dst):
    df = pd.read_csv(src, dtype=str)
    df.columns = df.columns.str.strip()
    if len(df):
        model = joblib.load(os.path.join(HERE, 'model.joblib'))
        p = np.clip(predict(model, make_X(df)), 0, 1)
    else:
        p = []
    pd.DataFrame({'p_alive_6m': p}).to_csv(dst, index=False)

if __name__ == '__main__':
    if len(sys.argv) != 3: sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
