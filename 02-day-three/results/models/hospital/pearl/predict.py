#!/usr/bin/env python3
"""Usage: python3 predict.py new_patients.csv out.csv"""
import os
import sys
import warnings

for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import joblib
import pandas as pd
from features import build
from train import predict

if len(sys.argv) != 3:
    sys.exit(__doc__)
data = pd.read_csv(sys.argv[1])
if len(data):
    p = predict(joblib.load(os.path.join(HERE, "model.joblib")), build(data))
else:
    p = []
pd.DataFrame({"p_alive_6m": p}).to_csv(sys.argv[2], index=False)
