"""Scoring code shared by training and predict.py. Each row is scored on its own."""
import numpy as np
from feats import features

def design(X, m):
    """Fill blanks with values learned in training, add 'was blank' flags, standardise."""
    cols = m['columns']
    A = X[cols].to_numpy(dtype=float)
    blank = np.isnan(A)
    A = np.where(blank, np.array(m['fill']), A)
    flags = blank[:, [cols.index(c) for c in m['flags']]].astype(float)
    Z = np.hstack([A, flags])
    return (Z - np.array(m['mean'])) / np.array(m['scale'])

def score(df, m):
    z = design(features(df), m) @ np.array(m['coef']) + m['intercept']
    return 1 / (1 + np.exp(-z))
