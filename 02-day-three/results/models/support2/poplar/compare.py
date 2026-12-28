"""Compares methods; writes oof.npy, which blend.py reads."""
import time, numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
from features import make_features
from models import candidates

d = pd.read_csv("patients.csv")
X = make_features(d)
y = (d["d.time"] > 182).astype(int).values
res = {}
for name, m in candidates().items():
    t = time.time()
    preds = []
    for rep in range(2):
        p = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(X, y):
            p[te] = clone(m).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        preds.append(p)
    res[name] = preds
    print(name, "auc %.4f acc %.4f brier %.4f" % tuple(np.mean([f(y, p) for p in preds]) for f in
          (roc_auc_score, lambda a, b: accuracy_score(a, b > 0.5), brier_score_loss)), "%.0fs" % (time.time() - t), flush=True)
np.save("oof.npy", np.array([res[n] for n in res]))
