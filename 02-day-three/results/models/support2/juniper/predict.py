import os
import sys
import pickle
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import feat  # noqa: E402


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 predict.py new_patients.csv out.csv")
    in_path, out_path = sys.argv[1], sys.argv[2]
    new = pd.read_csv(in_path, dtype=str, keep_default_na=True)
    with open(os.path.join(HERE, "models.pkl"), "rb") as f:
        bundle = pickle.load(f)
    X = feat.build(new)[bundle["columns"]]
    if len(X) == 0:
        pd.DataFrame({"p_alive_6m": []}).to_csv(out_path, index=False)
        return
    p_lr = bundle["logistic"].predict_proba(X)[:, 1]
    p_gb = bundle["lightgbm"].predict_proba(X)[:, 1]
    p = np.clip((p_lr + p_gb) / 2.0, 0.0, 1.0)
    pd.DataFrame({"p_alive_6m": p}).to_csv(out_path, index=False)


if __name__ == "__main__":
    main()
