"""python3 predict.py new_patients.csv out.csv"""
import os
import sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import joblib
import pandas as pd


def main(src, dst):
    df = pd.read_csv(src, dtype=str, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    df = df.reset_index(drop=True)
    p = joblib.load(os.path.join(HERE, "model.joblib")).predict(df) if len(df) else []
    pd.DataFrame({"p_alive_6m": p}).to_csv(dst, index=False)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python3 predict.py new_patients.csv out.csv")
    main(sys.argv[1], sys.argv[2])
