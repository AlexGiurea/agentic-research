"""Usage: python3 predict.py new_patients.csv out.csv
Writes one column, p_alive_6m: chance of being alive 182 days after arrival."""
import json, os, sys
import numpy as np
import pandas as pd


def design(d, spec):
    """Turn the spreadsheet into numbers. Empty or unreadable cells become NaN."""
    cols = []
    for c in spec["num"]:
        v = pd.to_numeric(d[c], errors="coerce").to_numpy(float) if c in d else np.full(len(d), np.nan)
        lo, hi = spec["range"][c]
        v = np.clip(v, lo, hi)
        cols.append(np.log1p(v) if c in spec["log"] else v)
    for c, levels in spec["cat"].items():
        s = d[c].astype("string").str.strip().str.lower() if c in d else pd.Series(pd.NA, index=d.index, dtype="string")
        if c + "_date" in d:  # flag left empty but a date is given: count as yes
            s = s.mask(s.isna() & d[c + "_date"].notna().to_numpy(bool), "yes")
        known = s.isin([k.lower() for k in levels]).fillna(False).to_numpy(bool)
        for k in levels[1:]:  # first level is the reference
            hit = (s == k.lower()).fillna(False).to_numpy(bool)
            cols.append(np.where(known, hit.astype(float), np.nan))
    return np.column_stack(cols)


def standardise_and_fill(X, m):
    """Scale, then fill each empty cell from that same patient's other values."""
    mu, sd, S = (np.asarray(m[k], float) for k in ("mean", "sd", "cov"))
    Z = (X - mu) / sd
    M = np.isnan(Z)
    for miss in np.unique(M, axis=0) if len(Z) else []:
        if miss.any():
            rows, seen = (M == miss).all(axis=1), ~miss
            fill = 0.0
            if seen.any():
                W = np.linalg.solve(S[np.ix_(seen, seen)], S[np.ix_(seen, miss)])
                fill = Z[np.ix_(rows, seen)] @ W
            Z[np.ix_(rows, miss)] = fill
    return Z


def predict(d, m):
    Z = standardise_and_fill(design(d, m["spec"]), m)
    return 1 / (1 + np.exp(-(Z @ np.asarray(m["coef"]) + m["intercept"])))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "model.json")) as f:
        model = json.load(f)
    data = pd.read_csv(sys.argv[1], dtype=str)
    pd.DataFrame({"p_alive_6m": predict(data, model)}).to_csv(sys.argv[2], index=False, float_format="%.6f")
