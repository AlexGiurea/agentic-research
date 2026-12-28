"""Tests the model and then builds the final one from all patients: python3 train.py"""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss, confusion_matrix

from features import make_features, NUMERIC, CATEGORIES
from modeling import fit, predict

d = pd.read_csv("patients.csv")
X = make_features(d)
y = (d["d.time"] > 182).astype(int).values
tr, te = train_test_split(np.arange(len(d)), test_size=0.2, random_state=7, stratify=y)


def scores(yy, p):
    return dict(n=len(yy), auc=roc_auc_score(yy, p), accuracy=accuracy_score(yy, p > 0.5),
                brier=brier_score_loss(yy, p))


linear, trees = fit(X.iloc[tr], y[tr])
p = predict(X.iloc[te], linear, trees)
print("held-out test", scores(y[te], p))
print("confusion [[died->died, died->alive],[alive->died, alive->alive]]", confusion_matrix(y[te], p > 0.5).tolist())
print("calibration")
for lo in np.arange(0, 1, 0.2):
    m = (p >= lo) & (p < lo + 0.2)
    print(f"  {lo:.1f}-{lo+0.2:.1f}: n={m.sum()} predicted={p[m].mean():.3f} actual={y[te][m].mean():.3f}")
print("sure cases", ((p < 0.2) | (p > 0.8)).mean())
for g in ["dzclass", "sex", "race"]:
    for v, idx in d.iloc[te].groupby(g).indices.items():
        if len(idx) > 40:
            print(" ", g, v, {k: round(float(x), 3) for k, x in scores(y[te][idx], p[idx]).items()})

oof = np.zeros(len(d))
for a, b in StratifiedKFold(10, shuffle=True, random_state=1).split(X, y):
    oof[b] = predict(X.iloc[b], *fit(X.iloc[a], y[a]))
print("10-fold cross-validation", scores(y, oof))

# How well does it cope when cells are empty?
rng = np.random.default_rng(0)
inputs = [c for c in NUMERIC + ["income", "dnr"] + list(CATEGORIES) if c in d.columns]
for frac in (0.1, 0.3):
    raw = d.iloc[te].copy()
    raw[inputs] = raw[inputs].mask(rng.random((len(te), len(inputs))) < frac)
    q = predict(make_features(raw), linear, trees)
    print("blanked", frac, scores(y[te], q), "mean predicted", q.mean())

# which information matters: drop in test AUC when it is shuffled
base = roc_auc_score(y[te], p)
groups = {c: [c] for c in X.columns if "=" not in c}
groups["disease"] = [c for c in X.columns if c.startswith(("dzgroup=", "dzclass="))]
groups["cancer status"] = [c for c in X.columns if c.startswith("ca=")]
groups["sex"] = ["sex=female", "sex=male"]
imp = {}
for name, cols in groups.items():
    drops = []
    for _ in range(5):
        S = X.iloc[te].copy()
        S[cols] = S[cols].values[rng.permutation(len(te))]
        drops.append(base - roc_auc_score(y[te], predict(S, linear, trees)))
    imp[name] = np.mean(drops)
print("importance", [(k, round(float(v), 4)) for k, v in sorted(imp.items(), key=lambda kv: -kv[1])[:12]])

linear, trees = fit(X, y)
with open("model_linear.json", "w") as f:
    json.dump(linear, f)
trees.save_model("model_trees.txt")
