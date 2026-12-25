#!/usr/bin/env python3
"""python3 predict.py new_patients.csv out.csv"""
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import predict  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 predict.py new_patients.csv out.csv")
    with open(os.path.join(HERE, "model.json")) as f:
        model = json.load(f)
    df = pd.read_csv(sys.argv[1], dtype=str, skip_blank_lines=False)
    p = predict(df, model) if len(df) else []
    pd.DataFrame({"p_alive_6m": p}).to_csv(sys.argv[2], index=False)
