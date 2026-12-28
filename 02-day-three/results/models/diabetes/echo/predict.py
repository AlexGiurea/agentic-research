"""Usage: python3 predict.py new_patients.csv out.csv"""
import os
import sys

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import joblib
import pandas as pd
from features import read

if len(sys.argv) != 3:
    sys.exit(__doc__)
model = joblib.load(os.path.join(HERE, "model.joblib"))
raw = read(sys.argv[1])
p = model.predict(raw) if len(raw) else []
pd.DataFrame({"p_back_30d": p}).to_csv(sys.argv[2], index=False)
