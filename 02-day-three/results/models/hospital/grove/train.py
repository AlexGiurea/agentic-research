"""Builds model.json from patients.csv and prints the test results quoted in report.md."""
import json, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
from predict import design, fill, predict

NUM = ["age", "long_term_conditions", "home_medicines", "earlier_stay_days", "falls_last_year", "weight_kg", "pulse_d1", "pulse_d3",
       "breaths_d1", "breaths_d3", "upper_pressure_d3", "fever_days_d1_d3", "lactate_d3", "egfr_d3", "albumin_d3",
       "haemoglobin_d3", "crp_d3", "troponin_d1"]
LOG = {"lactate_d3", "crp_d3", "troponin_d1", "earlier_stay_days"}
CAT = ["sex", "arrival", "main_problem", "lives", "walks_unaided", "oxygen_d3", "confused_d3"]

def fit(d, y):
    spec = {"numeric": {c: {"min": float(d[c].astype(float).min()), "max": float(d[c].astype(float).max()), "log": c in LOG} for c in NUM},
            "choice": {c: sorted(d[c].dropna().unique()) for c in CAT}}
    Z = design(d, spec); mean, sd = np.nanmean(Z, 0), np.nanstd(Z, 0); Z = (Z - mean) / sd
    m, S = np.zeros(Z.shape[1]), np.eye(Z.shape[1])
    for _ in range(15):
        F, K, _v = fill(Z, m, S); m = F.mean(0)
        S = ((F - m).T @ (F - m) + K) / len(F) + 1e-4 * np.eye(len(m))
    l = LogisticRegression(C=.1, max_iter=3000).fit(fill(Z, m, S)[0], y)
    return dict(spec=spec, mean=mean.tolist(), sd=sd.tolist(), m=m.tolist(), S=S.tolist(), w=l.coef_[0].tolist(), b=float(l.intercept_[0]))

d = pd.read_csv("patients.csv", dtype=str)
arr = pd.to_datetime(d.arrival_date)
y = (~((pd.to_datetime(d.death_date) - arr).dt.days <= 182)).astype(int).to_numpy()
R = 5; P = np.zeros((R, len(d)))
for r in range(R):
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=100 + r).split(d, y):
        P[r, te] = predict(d.iloc[te], fit(d.iloc[tr], y[tr]))
print("5x5-fold AUC %.4f  accuracy %.4f  Brier %.4f" % tuple(np.mean([[roc_auc_score(y, p), ((p > .5) == y).mean(), brier_score_loss(y, p)] for p in P], 0)))
p = P[0]
b = np.random.default_rng(0).integers(0, len(y), (500, len(y)))
print("95%% range AUC %s acc %s" % (np.percentile([roc_auc_score(y[i], p[i]) for i in b], [2.5, 97.5]).round(3), np.percentile([((p[i] > .5) == y[i]).mean() for i in b], [2.5, 97.5]).round(3)))
print(pd.crosstab(y, p > .5))
print(pd.DataFrame({"p": p, "y": y}).groupby(pd.cut(p, np.arange(0, 1.01, .1))).agg(n=("y", "size"), said=("p", "mean"), alive=("y", "mean")).round(3))
for g in ["main_problem", "sex"]:
    print(pd.DataFrame({k: [len(i), roc_auc_score(y[i], p[i]), ((p[i] > .5) == y[i]).mean(), p[i].mean(), y[i].mean()] for k, i in d.groupby(g).indices.items()}).T.round(3))
ag = pd.cut(d.age.astype(int), [0, 60, 70, 80, 200])
print(pd.DataFrame({str(k): [len(i), roc_auc_score(y[i], p[i]), ((p[i] > .5) == y[i]).mean(), p[i].mean(), y[i].mean()] for k, i in d.groupby(ag, observed=True).indices.items()}).T.round(3))
o = np.argsort(arr.to_numpy(), kind="stable"); tr, te = o[:4500], o[4500:]; q = predict(d.iloc[te], fit(d.iloc[tr], y[tr]))
print("Newest 1500 from older 4500: AUC %.3f acc %.3f, said %.3f, alive %.3f" % (roc_auc_score(y[te], q), ((q > .5) == y[te]).mean(), q.mean(), y[te].mean()))
M = fit(d, y); json.dump(M, open("model.json", "w"))
names = NUM + [f"{c}={l}" for c in CAT for l in M["spec"]["choice"][c][1:]] + ["palliative by day 3", "tube by day 3"]
print(pd.Series(M["w"], names).sort_values(key=abs, ascending=False).round(3).to_string())
