"""Re-creates model.joblib from patients.csv."""
import joblib
from features import read
from model import Model

d = read("patients.csv")
joblib.dump(Model(15, 500, 0.02).fit(d.drop(columns="readmitted"), (d.readmitted == "<30").astype(int)), "model.joblib", compress=3)
