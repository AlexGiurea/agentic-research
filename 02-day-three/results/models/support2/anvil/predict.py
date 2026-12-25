"""python3 predict.py new_patients.csv out.csv"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
import joblib
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import make_features
from train import predict

def main(src, dst):
    X = make_features(pd.read_csv(src, low_memory=False))
    fitted = joblib.load(os.path.join(HERE, "model.joblib"))
    p = predict(fitted, X) if len(X) else []
    pd.DataFrame({"p_alive_6m": p}).to_csv(dst, index=False)

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
