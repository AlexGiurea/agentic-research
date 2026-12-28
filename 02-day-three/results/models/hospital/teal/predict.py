"""python3 predict.py new_patients.csv out.csv"""
import json
import os
import sys

import numpy as np
import pandas as pd

from features import build

here = os.path.dirname(os.path.abspath(__file__))


def main(source, target):
    with open(os.path.join(here, 'model.json')) as f:
        m = json.load(f)
    raw = pd.read_csv(source, dtype=str)
    X = build(raw)[m['features']].to_numpy(float)
    empty = np.isnan(X)
    X = np.where(empty, np.array(m['median']), X)
    X = np.hstack([X, empty[:, m['indicator']].astype(float)])
    z = (X - np.array(m['mean'])) / np.array(m['scale'])
    p = 1 / (1 + np.exp(-(z @ np.array(m['coef']) + m['intercept'])))
    pd.DataFrame({'p_alive_6m': p}).to_csv(target, index=False)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
