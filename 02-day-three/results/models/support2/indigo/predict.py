"""Usage: python3 predict.py new_patients.csv out.csv"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import pickle
import sys
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import predict


def main(src, dst):
    # blank lines are kept, so that output rows always match input rows
    df = pd.read_csv(src, dtype=str, skip_blank_lines=False)
    df.columns = [str(c).strip() for c in df.columns]
    if len(df):
        with open(os.path.join(HERE, "model.pkl"), "rb") as f:
            sets = pickle.load(f)
        p = np.mean([predict(m, df) for m in sets], axis=0)
    else:
        p = []
    pd.DataFrame({"p_alive_6m": p}).to_csv(dst, index=False)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
