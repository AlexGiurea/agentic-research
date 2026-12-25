"""Computes the chance from model.json, using only numpy. page.html does the same sums."""
import numpy as np

EDGES = [0, 7, 14, 30, 60, 91, 135, 182]  # days; the time steps of the third model


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def trees(forest, X):
    """Sum of leaf values. A node is [column, limit, left, right, side for blanks]; a leaf is a number.
    All patients walk down a tree together, but each one's path depends only on their own row."""
    total = np.zeros(len(X))
    rows = np.arange(len(X))
    for tree in forest:
        col, left, right, side = (np.zeros(len(tree), dtype=int) for _ in range(4))
        limit, value = np.zeros(len(tree)), np.zeros(len(tree))
        leaf = np.ones(len(tree), dtype=bool)
        for i, node in enumerate(tree):
            if isinstance(node, list):
                col[i], limit[i], left[i], right[i], side[i] = node
                leaf[i] = False
            else:
                value[i] = node
        at = np.zeros(len(X), dtype=int)
        while True:
            r = rows[~leaf[at]]
            if not len(r):
                break
            n = at[r]
            v = X[r, col[n]]
            empty = np.isnan(v)
            v = np.where(empty & (side[n] == 2), 0.0, v)  # 2: a blank counts as zero
            go_left = np.where(np.isnan(v), side[n] == 0, v <= limit[n])
            at[r] = np.where(go_left, left[n], right[n])
        total += value[at]
    return total


def parts(model, X):
    lg = model["logit"]
    med = np.array(lg["median"])
    Z = np.column_stack([np.where(np.isnan(X), med, X), np.isnan(X[:, lg["flags"]])])
    Z = (Z - np.array(lg["mean"])) / np.array(lg["scale"])
    Z = np.clip(Z, -8, 8)  # keeps a mistyped, absurd value from swamping the sum
    p_logit = sigmoid(Z @ np.array(lg["coef"]) + lg["intercept"])
    p_lgb = sigmoid(trees(model["lgb"], X))
    p_xgb = sigmoid(model["xgb_base"] + trees(model["xgb"], X.astype(np.float32).astype(float)))
    alive = np.ones(len(X))
    for k in range(len(EDGES) - 1):
        step = np.column_stack([X, np.full(len(X), float(k))])
        alive *= 1 - sigmoid(trees(model["hazard"], step))
    return {"logit": p_logit, "lgb": p_lgb, "xgb": p_xgb, "hazard": alive}


def predict(model, X):
    return np.mean(list(parts(model, X).values()), axis=0)
