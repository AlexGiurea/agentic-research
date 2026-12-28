"""Usage: python3 predict.py new_patients.csv out.csv"""
import os, sys
os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"
import warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import joblib, numpy as np, pandas as pd
from features import make_features

def main(inp, out):
    bundle = joblib.load(os.path.join(HERE, "model.joblib"))
    df = pd.read_csv(inp)
    if len(df) == 0:
        pd.DataFrame({"p_alive_6m": []}).to_csv(out, index=False); return
    X = make_features(df)[bundle["columns"]]
    p = np.mean([m.predict_proba(X)[:, 1] for m in bundle["models"]], axis=0)
    pd.DataFrame({"p_alive_6m": np.clip(p, 0, 1)}).to_csv(out, index=False)

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
