"""python3 predict.py new_patients.csv out.csv"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
import warnings
warnings.filterwarnings("ignore")
import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import make_features


def main(src, dst):
    d = pd.read_csv(src, skip_blank_lines=False)
    p = np.empty(0)
    if len(d):
        p = joblib.load(os.path.join(HERE, "model.joblib")).predict(make_features(d))
    pd.DataFrame({"p_alive_6m": np.clip(p, 0.001, 0.999)}).to_csv(dst, index=False)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python3 predict.py new_patients.csv out.csv")
    main(sys.argv[1], sys.argv[2])
