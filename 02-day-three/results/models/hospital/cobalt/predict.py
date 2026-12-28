"""Usage: python3 predict.py new_patients.csv out.csv
Writes p_alive_6m, the chance of being alive 182 days after arrival, one row per patient."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import sys
import numpy as np
import pandas as pd
from features import build


def predict(X, m):
    """Each row is scored alone. Empty cells are estimated from that patient's other values."""
    Z = ((X[m["columns"]].clip(m["min"], m["max"], axis=1) - m["mean"]) / m["sd"]).to_numpy(float)
    mu, C, w = np.array(m["fill_mean"]), np.array(m["fill_cov"]), np.array(m["coef"])
    C = C + 1e-3 * np.eye(len(mu))
    out = np.empty(len(Z))
    cache = {}
    for i, z in enumerate(Z):
        gap = np.isnan(z)
        score, var = 0.0, 0.0
        if gap.any():
            key = gap.tobytes()
            if key not in cache:
                B = np.linalg.solve(C[np.ix_(~gap, ~gap)], C[np.ix_(~gap, gap)])
                left = C[np.ix_(gap, gap)] - C[np.ix_(gap, ~gap)] @ B
                cache[key] = B, max(float(w[gap] @ left @ w[gap]), 0.0)
            B, var = cache[key]
            z = z.copy()
            z[gap] = mu[gap] + (z[~gap] - mu[~gap]) @ B
        score = (m["intercept"] + z @ w) / np.sqrt(1 + np.pi * var / 8)
        out[i] = 1 / (1 + np.exp(-score))
    return out


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python3 predict.py new_patients.csv out.csv")
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "model.json")) as f:
        model = json.load(f)
    new = pd.read_csv(sys.argv[1], dtype=str, skip_blank_lines=False)
    pd.DataFrame({"p_alive_6m": predict(build(new), model)}).to_csv(sys.argv[2], index=False)
