"""Usage: python3 predict.py new_patients.csv out.csv"""
import json
import os
import sys

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import lightgbm as lgb
import pandas as pd

from features import make_features
from modeling import predict

HERE = os.path.dirname(os.path.abspath(__file__))


def main(src, dst):
    df = pd.read_csv(src)
    with open(os.path.join(HERE, "model_linear.json")) as f:
        linear = json.load(f)
    trees = lgb.Booster(model_file=os.path.join(HERE, "model_trees.txt"))
    p = predict(make_features(df), linear, trees) if len(df) else []
    pd.DataFrame({"p_alive_6m": p}).to_csv(dst, index=False)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
