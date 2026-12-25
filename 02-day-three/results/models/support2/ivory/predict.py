"""Usage: python3 predict.py new_patients.csv out.csv"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import joblib
import numpy as np
import pandas as pd

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
from features import build
from model import predict


def main(src, dst):
    df = pd.read_csv(src, encoding="utf-8-sig", low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    p = np.zeros(len(df))
    if len(df):
        p = predict(joblib.load(os.path.join(here, "model.joblib")), build(df))
    pd.DataFrame({"p_alive_6m": np.clip(p, 0.01, 0.99)}).to_csv(dst, index=False)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
