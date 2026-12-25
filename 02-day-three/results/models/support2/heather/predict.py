"""Usage: python3 predict.py new_patients.csv out.csv"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import pandas as pd

from features import matrix
from model import predict


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    try:
        df = pd.read_csv(sys.argv[1])
    except pd.errors.EmptyDataError:
        df = pd.DataFrame()
    with open(os.path.join(HERE, "model.json")) as f:
        model = json.load(f)
    p = predict(model, matrix(df)) if len(df) else np.array([])
    pd.DataFrame({"p_alive_6m": np.clip(p, 0, 1)}).to_csv(sys.argv[2], index=False)


if __name__ == "__main__":
    main()
