"""Rebuilds model.joblib from patients.csv (only needed if the data change)."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import joblib
import pandas as pd
from model import SurvivalModel

d = pd.read_csv("patients.csv")
joblib.dump(SurvivalModel().fit(d, (d["d.time"] > 182).astype(int).values), "model.joblib")
