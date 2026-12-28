"""python3 predict.py new_patients.csv out.csv"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
import warnings
import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train import predict  # noqa: E402


def main():
    if len(sys.argv) != 3:
        sys.exit('Usage: python3 predict.py new_patients.csv out.csv')
    df = pd.read_csv(sys.argv[1], dtype=str, skip_blank_lines=False)
    p = predict(joblib.load(os.path.join(HERE, 'model.joblib')), df) if len(df) else []
    pd.DataFrame({'p_alive_6m': np.clip(p, 0, 1)}).to_csv(sys.argv[2], index=False)


if __name__ == '__main__':
    main()
