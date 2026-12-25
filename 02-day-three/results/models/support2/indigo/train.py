"""Rebuilds model.pkl from patients.csv. Not needed for normal use."""
import pickle
import pandas as pd
from model import fit

d = pd.read_csv("patients.csv")
y = (d["d.time"] > 182).astype(int).values
with open("model.pkl", "wb") as f:
    pickle.dump([fit(d, y, seed=s) for s in range(3)], f)
