import os, sys
os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import joblib, numpy as np, pandas as pd
from common import prepare

def main(inp, out):
    bundle = joblib.load(os.path.join(here, 'model.joblib'))
    df = pd.read_csv(inp, skip_blank_lines=False)
    X = prepare(df)[bundle['columns']]
    if len(X):
        p = np.mean([m.predict_proba(X)[:,1] for m in bundle['models'].values()], axis=0)
    else:
        p = []
    pd.DataFrame({'p_alive_6m': np.clip(p, 0, 1)}).to_csv(out, index=False)

if __name__ == '__main__':
    if len(sys.argv) != 3: sys.exit('usage: python3 predict.py new_patients.csv out.csv')
    main(sys.argv[1], sys.argv[2])
