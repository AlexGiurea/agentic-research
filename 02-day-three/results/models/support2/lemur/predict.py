"""Usage: python3 predict.py new_patients.csv out.csv"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
import warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import joblib
import numpy as np
import pandas as pd
from features import build


def main(src, dst):
    df = pd.read_csv(src, skip_blank_lines=False, low_memory=False)
    b = joblib.load(os.path.join(HERE, 'model.joblib'))
    if len(df):
        X = build(df)[b['columns']]
        p = np.mean([m.predict_proba(X)[:, 1] for m in b['models']], axis=0)
    else:
        p = []
    pd.DataFrame({'p_alive_6m': np.clip(np.asarray(p, float), 0.001, 0.999)}).to_csv(dst, index=False)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('Usage: python3 predict.py new_patients.csv out.csv')
    main(sys.argv[1], sys.argv[2])
