"""python3 predict.py new_patients.csv out.csv
Writes the chance (0 to 1) of being back in hospital within 30 days, one row per hospital stay."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import joblib, lightgbm as lgb, numpy as np, pandas as pd
from features import build, died, read
from model import matrix

def main(src, dst):
    d = read(src); p = np.zeros(len(d))
    if len(d):
        m = joblib.load(os.path.join(HERE, "model.joblib"))
        a = matrix(build(d), m["encoder"], m["nums"])
        p = np.mean([lgb.Booster(model_str=b).predict(a, num_threads=1) for b in m["boosters"]], axis=0)
        p[died(d)] = 0.0     # patients recorded as having died cannot come back
    pd.DataFrame({"p_back_30d": np.clip(p, 0, 1)}).to_csv(dst, index=False)

if __name__ == "__main__":
    if len(sys.argv) != 3: sys.exit("Usage: python3 predict.py new_patients.csv out.csv")
    main(sys.argv[1], sys.argv[2])
