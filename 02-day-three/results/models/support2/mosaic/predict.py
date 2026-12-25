"""Predict the chance that a patient is alive after 182 days.

Usage:  python3 predict.py new_patients.csv out.csv
Reads a CSV in the same layout as patients.csv (any cell may be empty) and
writes out.csv with one column, p_alive_6m, one row per patient, same order.
"""
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 predict.py new_patients.csv out.csv")
    in_path, out_path = sys.argv[1], sys.argv[2]

    bundle = joblib.load(os.path.join(HERE, "model.joblib"))
    features = bundle["features"]

    df = pd.read_csv(in_path)
    # Outcome columns are not known for new patients and are never used.
    df = df.drop(columns=[c for c in ("death", "d.time") if c in df.columns])
    X = df.reindex(columns=features)
    for c in bundle["num"]:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    for c in bundle["cat"]:
        X[c] = X[c].astype("object").where(X[c].notna(), None)

    probs = np.mean([m.predict_proba(X)[:, 1] for m in bundle["models"]], axis=0)
    probs = np.clip(probs, 0.0, 1.0)
    pd.DataFrame({"p_alive_6m": probs}).to_csv(out_path, index=False)


if __name__ == "__main__":
    main()
