"""Turns model inputs into a probability using the numbers saved in model.json.
The web page (page.html) does exactly the same arithmetic in JavaScript."""
import math
import numpy as np

LOGS = ['bili', 'crea', 'bun', 'wblc', 'pafi', 'glucose', 'urine', 'hday']
DEVS = ['meanbp', 'hrt', 'resp', 'temp', 'sod', 'ph', 'wblc']

def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))

def linear_inputs(f, dev_center):
    """f: dict of inputs for ONE patient (NaN = blank)."""
    f = dict(f)
    for c in LOGS:
        f['log_' + c] = math.log1p(max(f[c], 0.0)) if not math.isnan(f[c]) else math.nan
    for c in DEVS:
        f['dev_' + c] = abs(f[c] - dev_center[c])
    return f

def linear_part(f, m):
    g = linear_inputs(f, m['dev_center'])
    z = m['intercept']
    for name, w, fill, mu, sd in zip(m['names'], m['coef'], m['fill'], m['mean'], m['sd']):
        if name.startswith('na_'):
            v = 1.0 if math.isnan(g[name[3:]]) else 0.0
        else:
            v = g[name]
            if math.isnan(v):
                v = fill
        z += w * min(6.0, max(-6.0, (v - mu) / sd))
    return sigmoid(z)

def tree_part(f, m):
    x = [f[n] for n in m['names']]
    total = 0.0
    for node in m['trees']:
        while 'v' not in node:
            v = x[node['f']]
            nan = math.isnan(v)
            if nan and node['m'] != 'NaN':
                v, nan = 0.0, False
            if (node['m'] == 'NaN' and nan) or (node['m'] == 'Zero' and abs(v) <= 1e-35):
                node = node['l'] if node['d'] else node['r']
            else:
                node = node['l'] if v <= node['t'] else node['r']
        total += node['v']
    return sigmoid(total)

def predict(features, model):
    """features: DataFrame from features.build. Each row is scored by itself."""
    out = []
    for f in features.to_dict('records'):
        out.append(0.5 * linear_part(f, model['linear']) + 0.5 * tree_part(f, model['trees']))
    return np.array(out)
