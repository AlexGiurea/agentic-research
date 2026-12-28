"""Rebuilds model.joblib from patients.csv:  python3 train.py"""
import joblib
import pandas as pd
from features import make_features
from model import Model

d = pd.read_csv("patients.csv")
y = (~((d["death"] == 1) & (d["d.time"] <= 182))).astype(int).values
joblib.dump(Model().fit(make_features(d), y), "model.joblib", compress=3)
