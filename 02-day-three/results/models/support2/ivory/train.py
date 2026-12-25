"""Rebuilds the saved model from patients.csv:  python3 train.py"""
import os
import joblib
import pandas as pd
from features import build
from model import fit_gaps_model, make_model

here = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(os.path.join(here, "patients.csv"))
y = (d["d.time"] >= 182).astype(int)      # everyone still alive was followed for at least 344 days
X = build(d)
joblib.dump({"full": make_model().fit(X, y), "gaps": fit_gaps_model(X, y)},
            os.path.join(here, "model.joblib"), compress=3)
