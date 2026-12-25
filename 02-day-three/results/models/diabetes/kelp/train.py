"""Rebuilds model.joblib: tests once on 20% of patients kept aside, then trains on everyone."""
import warnings; warnings.filterwarnings("ignore")
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score as auc, brier_score_loss, log_loss
from sklearn.model_selection import GroupShuffleSplit
from predict import NUM, features, read
from model_def import Ensemble

SET = dict(trees=450, seeds=3, C=0.01, w=0.5)
d = read("patients.csv")
y = (d.readmitted == "<30").astype(int).to_numpy()
g = d.patient_nbr.to_numpy()
med = {c: float(pd.to_numeric(d[c]).median()) for c in NUM}
med["age"] = 70.0
X = features(d, med)
tr, te = next(GroupShuffleSplit(1, test_size=.2, random_state=7).split(X, y, g))
m = Ensemble(med, **SET).fit(X.iloc[tr], y[tr])
p, t = m.predict(X.iloc[te]), y[te]
print("n", len(te), "patients", len(set(g[te])), "rate", t.mean())
print("AUC", auc(t, p), "acc", ((p >= .5) == t).mean(), "always-no acc", 1 - t.mean(), "flagged", (p >= .5).sum(), "right", t[p >= .5].sum())
print("brier", brier_score_loss(t, p), "vs", t.mean() * (1 - t.mean()))
print("AUC prior inpatient only", auc(t, X.iloc[te].number_inpatient))
rng = np.random.default_rng(0); by = pd.DataFrame({"g": g[te], "i": range(len(te))}).groupby("g").i.apply(list).tolist()
bs = [auc(t[i], p[i]) for i in (np.concatenate([by[k] for k in rng.integers(0, len(by), len(by))]) for _ in range(200))]
print("95% range", np.percentile(bs, [2.5, 97.5]))
o = np.argsort(-p)
for f in (.05, .1, .2, .5):
    k = int(f * len(o)); print("top", f, "n", k, "rate", t[o[:k]].mean(), "caught", t[o[:k]].sum() / t.sum())
b = pd.qcut(p, 10, labels=False, duplicates="drop")
print(pd.DataFrame({"b": b, "p": p, "y": t}).groupby("b").agg(p=("p", "mean"), y=("y", "mean")).round(3).T.to_string())
T = d.iloc[te].assign(p=p, y=t)
for c in ("race", "gender", "age"):
    for k, q in T.groupby(c):
        if len(q) > 200: print(c, k, len(q), "AUC", round(auc(q.y, q.p), 3), "pred", round(q.p.mean(), 3), "actual", round(q.y.mean(), 3))
f = T[~T.sort_values("encounter_id", key=lambda s: s.astype(int)).duplicated("patient_nbr").reindex(T.index)]
print("one stay per patient AUC", auc(f.y, f.p), f.y.mean())
raw = d.iloc[te].copy()
for frac in (.1, .3):
    q = raw.mask(rng.random(raw.shape) < frac, "")
    print("blank", frac, "AUC", auc(t, m.predict(features(q, med))))
joblib.dump(Ensemble(med, **SET).fit(X, y), "model.joblib", compress=3)
