"""Usage: python3 predict.py new_patients.csv out.csv"""
import os
import sys
import warnings

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
warnings.filterwarnings("ignore")
import pickle
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from survival_features import features


def main(src, dst):
    df = pd.read_csv(src)
    if len(df):
        with open(os.path.join(HERE, "model.pkl"), "rb") as f:
            p = pickle.load(f).predict(features(df))
    else:
        p = []
    pd.DataFrame({"p_alive_6m": p}).to_csv(dst, index=False)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
