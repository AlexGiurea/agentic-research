"""Usage: python3 predict.py new_patients.csv out.csv"""
import os
import sys

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"

import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import features


def main(source, target):
    d = pd.read_csv(source)
    b = joblib.load(os.path.join(HERE, "model.joblib"))
    if len(d):
        X = features(d, b["drop"])[b["columns"]].fillna(b["fill"])
        p = np.mean([m.predict_proba(X)[:, 1] for m in b["models"]], axis=0)
    else:
        p = []
    pd.DataFrame({"p_alive_6m": p}).to_csv(target, index=False)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
