"""Usage: python3 predict.py new_patients.csv out.csv"""
import os
import sys

import pandas as pd

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
from features import make_features  # noqa: E402
from model import load, predict_one_model  # noqa: E402


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    patients = pd.read_csv(sys.argv[1])
    model = load(os.path.join(here, "model.json"))
    p = predict_one_model(model, make_features(patients).to_numpy()) if len(patients) else []
    pd.DataFrame({"p_alive_6m": p}).to_csv(sys.argv[2], index=False)


if __name__ == "__main__":
    main()
