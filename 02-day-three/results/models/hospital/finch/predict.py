#!/usr/bin/env python3
"""python3 predict.py new_patients.csv out.csv"""
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import build

def main(src, dst):
    m = json.load(open(os.path.join(HERE, 'model.json')))
    df = pd.read_csv(src, dtype=str, skip_blank_lines=False)
    X = build(df)[m['columns']]
    Z = np.hstack([X.fillna(pd.Series(m['median'], index=X.columns)).values,
                   X[m['gap_columns']].isna().values.astype(float)])
    p = 1 / (1 + np.exp(-(m['intercept'] + Z @ np.array(m['weights']))))
    pd.DataFrame({'p_alive_6m': p}).to_csv(dst, index=False)

if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('usage: python3 predict.py new_patients.csv out.csv')
    main(sys.argv[1], sys.argv[2])
