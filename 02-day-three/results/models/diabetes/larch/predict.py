"""Usage: python3 predict.py new_patients.csv out.csv"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json
import numpy as np, pandas as pd
from common import *


def score(df, model):
    enc = model["enc"]
    t = table(df)
    X = encode(t, enc)
    z = linear_matrix(X, enc) @ np.array(model["coef"]) + model["intercept"]
    linear = 1 / (1 + np.exp(-z))

    raw = np.zeros(len(X))
    def walk(node, rows):
        if not isinstance(node, list):
            raw[rows] += node
            return
        f, th, left, right = node
        x = X[rows, f]
        go = np.isin(x, th) if isinstance(th, list) else x <= th
        if go.any():
            walk(left, rows[go])
        if not go.all():
            walk(right, rows[~go])
    for tr in model["trees"]:
        if len(X):
            walk(tr, np.arange(len(X)))
    p = (linear + 1 / (1 + np.exp(-raw))) / 2
    # A patient recorded as having died cannot come back.
    p[t.discharge_disposition_id.isin(DIED).to_numpy()] = 0.0
    return p


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    here = os.path.dirname(os.path.abspath(__file__))
    model = json.load(open(os.path.join(here, "model.json")))
    pd.DataFrame({"p_back_30d": score(read(sys.argv[1]), model)}).to_csv(sys.argv[2], index=False)
