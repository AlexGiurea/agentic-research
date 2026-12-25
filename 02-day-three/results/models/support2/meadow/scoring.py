"""Scores patients from model.json (plain numpy, no model libraries needed)."""
import json, os
import numpy as np
import pandas as pd
from features import CATS, DZ_CLASS, DZ_FREQ, clean, smooth_X, tree_X

HERE = os.path.dirname(os.path.abspath(__file__))

def load():
    with open(os.path.join(HERE, 'model.json')) as f:
        return json.load(f)

def _tree(t, X):
    f, thr, l, r, dl, v = (np.array(t[k]) for k in ('f', 't', 'l', 'r', 'd', 'v'))
    node = np.zeros(len(X), int); rows = np.arange(len(X))
    while True:
        act = f[node] >= 0
        if not act.any():
            return v[node]
        n = node[act]; x = X[rows[act], f[n]]
        left = np.where(np.isnan(x), dl[n] == 1, x <= thr[n])
        node[act] = np.where(left, l[n], r[n])

def _score_clean(m, d):
    """Average of four models on the log-odds scale."""
    S = smooth_X(d)[m['lr']['names']].values
    parts = [((S - m['lr']['mean']) / m['lr']['scale']) @ np.array(m['lr']['coef']) + m['lr']['b']]
    X = tree_X(d)[m['tree_names']].values.astype(np.float32).astype(float)
    for g in m['gbms']:
        parts.append(g['b'] + g['k'] * sum(_tree(t, X) for t in g['trees']))
    parts = [np.clip(p, -9.21, 9.21) for p in parts]
    return 1 / (1 + np.exp(-np.mean(parts, axis=0)))

def score(m, raw):
    raw = raw.reset_index(drop=True)
    d = clean(raw)
    p = np.zeros(len(d))
    known = d.dzgroup.notna().values
    if known.any():
        p[known] = _score_clean(m, d[known].reset_index(drop=True))
    if (~known).any():   # disease group blank: average over the groups it could be
        cls = raw['dzclass'].astype('string').str.strip().tolist() if 'dzclass' in raw else [None] * len(raw)
        W = np.zeros((len(d), 8))
        for i in np.where(~known)[0]:
            c = cls[i] if isinstance(cls[i], str) else None
            g = DZ_CLASS.get(c, list(range(8)))
            W[i, g] = DZ_FREQ[g] / DZ_FREQ[g].sum()
        for g in range(8):
            r = raw[~known].copy().reset_index(drop=True)
            r['dzgroup'] = CATS['dzgroup'][g]
            p[~known] += W[~known, g] * _score_clean(m, clean(r))
    return p
