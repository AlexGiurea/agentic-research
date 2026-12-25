"""Usage: python3 predict.py new_patients.csv out.csv"""
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import build  # noqa: E402
from score import predict   # noqa: E402

def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with open(os.path.join(HERE, "model.json")) as fh:
        model = json.load(fh)
    patients = pd.read_csv(sys.argv[1])
    p = predict(build(patients), model)
    pd.DataFrame({"p_alive_6m": p}).to_csv(sys.argv[2], index=False)

if __name__ == "__main__":
    main()
