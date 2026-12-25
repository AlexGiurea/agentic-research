"""python3 predict.py new_patients.csv out.csv"""
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import predict_from_model  # noqa: E402


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 predict.py new_patients.csv out.csv")
    with open(os.path.join(HERE, "model.json")) as f:
        model = json.load(f)
    df = pd.read_csv(sys.argv[1], skip_blank_lines=False)  # an all-empty row is still a patient
    p = predict_from_model(df, model) if len(df) else []
    pd.DataFrame({"p_alive_6m": p}).to_csv(sys.argv[2], index=False)


if __name__ == "__main__":
    main()
