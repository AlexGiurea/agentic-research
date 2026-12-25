"""python3 predict.py new_patients.csv out.csv -> chance of being alive 182 days after arrival."""
import os
os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = '1'
import sys
import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import make_features  # noqa: E402


def main(src, dst):
    df = pd.read_csv(src, skip_blank_lines=False)
    p = np.zeros(0)
    if len(df):
        p = joblib.load(os.path.join(HERE, 'model.joblib')).predict_proba(make_features(df))[:, 1]
    pd.DataFrame({'p_alive_6m': np.clip(p, 0.001, 0.999)}).to_csv(dst, index=False)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('Usage: python3 predict.py new_patients.csv out.csv')
    main(sys.argv[1], sys.argv[2])
