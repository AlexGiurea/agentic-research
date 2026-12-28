# Usage: python3 predict.py new_patients.csv out.csv
# Writes one column p_alive_6m: chance the patient is alive 182 days after study entry.
import os, sys
import warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, joblib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import encode

def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 predict.py new_patients.csv out.csv")
    new = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=True)
    bundle = joblib.load(os.path.join(HERE, "model.joblib"))
    X = encode(new)
    p = bundle["model"].predict_proba(X)[:, 1]
    p = np.clip(p, 0.0, 1.0)
    pd.DataFrame({"p_alive_6m": p}).to_csv(sys.argv[2], index=False)

if __name__ == "__main__":
    main()
