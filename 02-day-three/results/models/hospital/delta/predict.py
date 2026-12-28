"""Usage: python3 predict.py new_patients.csv out.csv"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
import warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import joblib
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from features import build


def main(src, dst):
    m = joblib.load(os.path.join(HERE, "model.joblib"))
    df = pd.read_csv(src, dtype=str, skip_blank_lines=False)
    p = []
    if len(df):
        X = build(df)[m["columns"]].clip(m["low"], m["high"], axis=1)  # limit typing errors to the range seen
        p = m["model"].predict_proba(X)[:, 1]
    pd.DataFrame({"p_alive_6m": p}).to_csv(dst, index=False)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
