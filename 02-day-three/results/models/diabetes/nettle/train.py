"""Rebuilds the saved model from patients.csv:  python3 train.py"""
import joblib, numpy as np
from features import build, died, read
from model import blank_cells, encoder, matrix, new_lgb, num_cols
d = read("patients.csv"); d = d[~died(d)].reset_index(drop=True)
y = (d.readmitted == "<30").astype(int).values
x = build(d); e = encoder(x); n = num_cols(x); A = matrix(x, e, n)
boosters = []
for s in range(3):   # each round also learns from a copy with 12% of cells blanked, to cope with gaps
    B = matrix(build(blank_cells(d, .12, 100+s)), e, n)
    boosters.append(new_lgb(s).fit(np.vstack([A, B]), np.r_[y, y]).booster_.model_to_string())
joblib.dump({"encoder": e, "nums": n, "boosters": boosters}, "model.joblib", compress=3)
