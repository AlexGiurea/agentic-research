import numpy as np, pandas as pd
from model_lib import features, make_models, CATS, NUM
def mask(d, frac, rng):
    """Blank out random cells, so the models learn to cope with empty ones."""
    d = d.copy()
    for c in list(CATS)+NUM:
        d[c] = d[c].astype(object).where(rng.random(len(d)) >= frac, np.nan)
    return d
def fit_blend(d, y, aug=.15, w=1., seeds=3):
    rng = np.random.default_rng(5)
    if aug:
        X = pd.concat([features(d), features(mask(d, aug, rng))], ignore_index=True); Y = np.r_[y, y]; W = np.r_[np.ones(len(y)), np.full(len(y), w)]
    else: X, Y, W = features(d), y, np.ones(len(y))
    ms = []
    m = make_models(C=.005)['logistic']; m.fit(X, Y, m__sample_weight=W); ms.append((m, .3))
    for s in range(seeds):
        g = make_models(seed=s)['boosting']; g.fit(X, Y, sample_weight=W); ms.append((g, .7/seeds))
    return ms
def predict_blend(ms, d):
    X = features(d); return sum(w*m.predict_proba(X)[:,1] for m, w in ms)
