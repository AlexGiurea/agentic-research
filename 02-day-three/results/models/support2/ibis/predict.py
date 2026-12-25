"""python3 predict.py new_patients.csv out.csv"""
import os
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import joblib
import numpy as np
import pandas as pd
from features import make_features


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 predict.py new_patients.csv out.csv")
    patients = pd.read_csv(sys.argv[1])
    models = joblib.load(HERE / "model.joblib")
    if len(patients):
        X = make_features(patients)
        p = np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)
    else:
        p = []
    pd.DataFrame({"p_alive_6m": p}).to_csv(sys.argv[2], index=False)


if __name__ == "__main__":
    main()
