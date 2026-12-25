"""Predict the chance each patient is alive after 182 days, using only day-3 information.

Usage: python3 predict.py new_patients.csv out.csv
Output: one column, p_alive_6m, one row per patient, in the same order as the input.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, pandas as pd, joblib
from model_def import FEATS, NUM, CAT  # noqa: F401  (classes needed to load the model)

def main(inp, outp):
    raw = pd.read_csv(inp)
    X = pd.DataFrame(index=raw.index)
    for c in FEATS:
        X[c] = raw[c] if c in raw.columns else np.nan   # missing or empty cells are fine
    for c in NUM:
        X[c] = pd.to_numeric(X[c], errors='coerce')
    for c in CAT:
        X[c] = X[c].astype('object').where(X[c].notna(), None)
    model = joblib.load(os.path.join(HERE, 'model.joblib'))
    p = np.clip(model.predict_proba(X)[:, 1], 0.0, 1.0)
    pd.DataFrame({'p_alive_6m': np.round(p, 4)}).to_csv(outp, index=False)

if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('usage: python3 predict.py new_patients.csv out.csv')
    main(sys.argv[1], sys.argv[2])
