# Usage: python3 predict.py new_patients.csv out.csv
# Writes one column, p_alive_6m: chance the patient is alive after 182 days, using only day-3 information.
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, pandas as pd, joblib
import warnings; warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import make_features

def main():
    src, dst = sys.argv[1], sys.argv[2]
    df = pd.read_csv(src, dtype=str, keep_default_na=True)
    model = joblib.load(os.path.join(HERE, "model.pkl"))
    X = make_features(df)
    p = model.predict_proba(X)[:, 1] if len(df) else np.array([])
    p = np.clip(p, 0.0, 1.0)
    pd.DataFrame({"p_alive_6m": p}).to_csv(dst, index=False)

if __name__ == "__main__":
    main()
