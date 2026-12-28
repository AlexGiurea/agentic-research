"""Usage: python3 predict.py new_patients.csv out.csv"""
import os, sys, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, joblib

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
from features import make_features

new = pd.read_csv(sys.argv[1])
if len(new):
    models = joblib.load(os.path.join(here, "model.joblib"))
    X = make_features(new)
    p = np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)
else:
    p = []
pd.DataFrame({"p_alive_6m": p}).to_csv(sys.argv[2], index=False)
