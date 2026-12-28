#!/usr/bin/env python3
"""python3 predict.py new_patients.csv out.csv"""
import json, os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import score

def main(src, dst):
    with open(os.path.join(HERE, 'model.json')) as f:
        m = json.load(f)
    df = pd.read_csv(src)
    pd.DataFrame({'p_alive_6m': score(df, m)}).to_csv(dst, index=False)

if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
