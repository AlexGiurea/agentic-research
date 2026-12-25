"""Runs the saved model (model.json). The web page does the same arithmetic in JavaScript."""
import json
import numpy as np


def predict_one_model(m, X):
    """X: 2-D array in the column order of m['names']; NaN means blank."""
    lr = m["logistic"]
    miss = np.isnan(X)
    filled = np.where(miss, lr["median"], X)
    z = (filled - lr["median"]) * np.array(lr["weight"])
    z = lr["intercept"] + z.sum(axis=1) + miss @ np.array(lr["missing_weight"])
    p_logit = 1 / (1 + np.exp(-z))

    total = np.zeros(len(X))
    for tree in m["trees"]:
        for i, row in enumerate(X):
            node = tree
            while isinstance(node, list):
                feature, threshold, blank_left, nan_is_missing, left, right = node
                v = row[feature]
                if np.isnan(v) and not nan_is_missing:
                    v = 0.0
                go_left = blank_left if np.isnan(v) else v <= threshold
                node = left if go_left else right
            total[i] += node
    p_trees = 1 / (1 + np.exp(-total))
    return (p_logit + p_trees) / 2


def load(path):
    with open(path) as f:
        return json.load(f)
