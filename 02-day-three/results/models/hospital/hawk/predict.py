"""python3 predict.py new_patients.csv out.csv"""
import os, sys
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '1')
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import joblib
import pandas as pd
from features import build, read

def main(src, dst):
    m = joblib.load(os.path.join(here, 'model.joblib'))
    df = read(src)
    if len(df) == 0:
        pd.DataFrame({'p_alive_6m': []}).to_csv(dst, index=False)
        return
    X = build(df)[m['columns']].clip(m['low'], m['high'], axis=1)  # keep extreme typos within the range seen before
    pd.DataFrame({'p_alive_6m': m['model'].predict_proba(X)[:, 1]}).to_csv(dst, index=False)

if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('Use: python3 predict.py new_patients.csv out.csv')
    main(sys.argv[1], sys.argv[2])
