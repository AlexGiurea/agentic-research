"""Usage: python3 predict.py new_patients.csv out.csv"""
import os, sys, warnings
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v] = '1'
warnings.filterwarnings('ignore')
import joblib, numpy as np, pandas as pd

def main(src, dst):
    here = os.path.dirname(os.path.abspath(__file__))
    df = pd.read_csv(src, low_memory=False)
    p = np.array([])
    if len(df):
        p = joblib.load(os.path.join(here, 'model.joblib')).predict(df)
    pd.DataFrame({'p_alive_6m': np.clip(p, 0.01, 0.99)}).to_csv(dst, index=False)

if __name__ == '__main__':
    if len(sys.argv) != 3: sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
