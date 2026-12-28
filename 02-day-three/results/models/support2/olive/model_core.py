"""Turns a table of patients into numbers and scores them with the saved model (model.json)."""
import json
import numpy as np
import pandas as pd

# Everything listed here is known by study day 3. Nothing about what happened later is used.
NUM = ['age', 'num.co', 'scoma', 'aps', 'hday', 'diabetes', 'dementia', 'meanbp', 'wblc', 'hrt', 'resp',
       'temp', 'pafi', 'alb', 'bili', 'crea', 'sod', 'ph', 'glucose', 'bun', 'urine', 'adlp', 'adls']
DZ = ['ARF/MOSF w/Sepsis', 'CHF', 'COPD', 'Cirrhosis', 'Colon Cancer', 'Coma', 'Lung Cancer', 'MOSF w/Malig']


def features(d):
    def num(c):
        return pd.to_numeric(d[c], errors='coerce') if c in d else pd.Series(np.nan, index=d.index)

    def text(c):
        if c not in d:
            return pd.Series(np.nan, index=d.index, dtype=object)
        return d[c].astype(object).map(lambda v: v.strip() if isinstance(v, str) else v)

    X = {c: num(c) for c in NUM}
    X['male'] = text('sex').map({'male': 1., 'female': 0.})
    X['cancer'] = text('ca').map({'no': 0., 'yes': 1., 'metastatic': 2.})
    group = text('dzgroup')
    for z in DZ:
        X['dz_' + z] = (group == z).astype(float).where(group.isin(DZ))
    # A do-not-resuscitate order counts only if it existed by day 3.
    status, day = text('dnr'), num('dnrday')
    flag = pd.Series(np.nan, index=d.index)
    flag[status == 'no dnr'] = 0
    flag[status == 'dnr before sadm'] = 1
    later = status == 'dnr after sadm'
    flag[later & (day <= 3)] = 1
    flag[later & (day > 3)] = 0
    X['dnr_by_day3'] = flag
    return pd.DataFrame(X, index=d.index).astype(float)


def logistic_inputs(F, M):
    """F is the filled feature table. Adds bend points and 'was blank' markers."""
    cols = []
    for kind, c, k in M['lr']['terms']:
        v = F[c].to_numpy()
        if kind == 'value':
            cols.append(np.where(np.isnan(v), M['median'][c], v))
        elif kind == 'above':
            cols.append(np.maximum(np.where(np.isnan(v), M['median'][c], v) - k, 0))
        else:
            cols.append(np.isnan(v).astype(float))
    return np.column_stack(cols)


def fill(X, M):
    return X.fillna({c: M['median'][c] for c in M['always_fill']})


def tree_sum(trees, A, strict):
    """Each tree is a list of nodes: [feature, threshold, left, right, blank_goes_to] or [value]."""
    total = np.zeros(len(A))
    for i, row in enumerate(A.tolist()):
        for t in trees:
            node = t[0]
            while len(node) > 1:
                f, thr, left, right, blank = node
                v = row[f]
                if v != v:
                    node = t[blank]
                else:
                    node = t[left if (v < thr if strict else v <= thr) else right]
            total[i] += node[0]
    return total


def predict(d, M):
    F = fill(features(d), M)
    Z = (logistic_inputs(F, M) - M['lr']['mean']) / M['lr']['sd']
    sig = lambda z: 1 / (1 + np.exp(-z))
    p_lr = sig(Z @ np.array(M['lr']['coef']) + M['lr']['intercept'])
    A = F[M['columns']].to_numpy()
    p_lgb = sig(tree_sum(M['lgb'], A, strict=False))
    p_xgb = sig(tree_sum(M['xgb']['trees'], A.astype(np.float32).astype(float), strict=True) + M['xgb']['base'])
    return (p_lr + p_lgb + p_xgb) / 3


def load(path):
    with open(path) as f:
        return json.load(f)
