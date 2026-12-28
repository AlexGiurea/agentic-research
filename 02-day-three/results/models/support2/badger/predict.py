"""Usage: python3 predict.py new_patients.csv out.csv"""
import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True
import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import make_features


def main(src, dst):
    X = make_features(pd.read_csv(src, skip_blank_lines=False))
    saved = joblib.load(os.path.join(HERE, "model.joblib"))
    X = X.fillna(saved["fill"])
    p = np.mean([m.predict_proba(X)[:, 1] for m in saved["models"]], axis=0) if len(X) else []
    pd.DataFrame({"p_alive_6m": p}).to_csv(dst, index=False)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
