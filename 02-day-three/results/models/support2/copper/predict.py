"""Predict the chance that each patient is alive after 182 days.

Usage: python3 predict.py new_patients.csv out.csv
Input: same layout as patients.csv (outcome columns are ignored if present).
Output: out.csv with one column p_alive_6m, one row per input patient, same order.
"""
import os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import joblib
from features import make_matrix


def predict_frame(df, bundle):
    X, _, _, _ = make_matrix(df, bundle["medians"], bundle["categories"])
    p_lr = bundle["logreg"].predict_proba(bundle["scaler"].transform(X))[:, 1]
    p_gb = bundle["lgbm"].predict_proba(X)[:, 1]
    p = (p_lr + p_gb) / 2
    return np.clip(p, 0.0, 1.0)


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 predict.py new_patients.csv out.csv")
    inp, outp = sys.argv[1], sys.argv[2]
    bundle = joblib.load(os.path.join(HERE, "model.joblib"))
    df = pd.read_csv(inp)
    p = predict_frame(df, bundle)
    pd.DataFrame({"p_alive_6m": p}).to_csv(outp, index=False)


if __name__ == "__main__":
    main()
