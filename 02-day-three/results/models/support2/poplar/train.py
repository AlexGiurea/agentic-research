"""Tests the final model on patients it was not trained on, then trains it on everyone and saves it.
Run:  python3 train.py"""
import warnings, numpy as np, pandas as pd, joblib
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from features import make_features
from models import candidates
warnings.filterwarnings("ignore", category=FutureWarning)

USE = ["logistic", "forest", "lightgbm", "xgboost"]
d = pd.read_csv("patients.csv")
y = (d["d.time"] > 182).astype(int).values
raw = d.drop(columns=["death", "d.time"])
X = make_features(raw)


def blank(frame, share, seed):
    rng = np.random.default_rng(seed)
    return frame.mask(rng.random(frame.shape) < share)


def fit(idx, augment):
    Xt, yt = X.iloc[idx], y[idx]
    if augment:  # also learn from a copy with some cells emptied
        Xt = pd.concat([Xt, make_features(blank(raw.iloc[idx], 0.25, 1))])
        yt = np.concatenate([yt, yt])
    return [clone(candidates()[n]).fit(Xt, yt) for n in USE]


def predict(ms, Z):
    return np.mean([m.predict_proba(Z)[:, 1] for m in ms], axis=0)


groups = {"Type of illness": ["dzgroup", "dzclass"], "Age": ["age"], "Cancer status": ["ca"],
          "Overall sickness score (aps)": ["aps"], "Coma score": ["scoma"],
          "Help needed with daily tasks": ["adlp", "adls", "adlsc"], "Do-not-resuscitate order": ["dnr", "dnrday"],
          "Days in hospital before study": ["hday"], "Blood and urine tests": ["wblc", "alb", "bili", "crea", "sod", "ph", "glucose", "bun", "urine", "pafi"],
          "Heart rate, blood pressure, breathing, temperature": ["meanbp", "hrt", "resp", "temp"],
          "Other illnesses": ["num.co", "diabetes", "dementia"], "Sex, race, income, education": ["sex", "race", "income", "edu"]}

for augment in (False, True):
    scores = {s: np.zeros(len(y)) for s in (0.0, 0.1, 0.3)}
    drop = {g: np.zeros(len(y)) for g in groups}
    for tr, te in StratifiedKFold(10, shuffle=True, random_state=123).split(X, y):
        ms = fit(tr, augment)
        for s in scores:
            scores[s][te] = predict(ms, make_features(blank(raw.iloc[te], s, 7)) if s else X.iloc[te])
        rng = np.random.default_rng(5)
        for g, cols in groups.items():
            z = raw.iloc[te].copy()
            z[cols] = z[cols].iloc[rng.permutation(len(z))].values
            drop[g][te] = predict(ms, make_features(z))
    print("augment", augment)
    for s, p in scores.items():
        print("  share of cells emptied %.1f: auc %.4f acc %.4f" % (s, roc_auc_score(y, p), ((p > .5) == y).mean()))
    p = scores[0.0]
    for lo, hi in [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)]:
        m = (p >= lo) & (p < hi)
        print("  band %.1f-%.1f n=%d predicted %.3f actual %.3f acc %.3f" % (lo, hi, m.sum(), p[m].mean(), y[m].mean(), ((p[m] > .5) == y[m]).mean()))
    print("  importance (drop in auc):", sorted(((round(roc_auc_score(y, p) - roc_auc_score(y, v), 4), g) for g, v in drop.items()), reverse=True))
    for c in ["dzgroup", "sex", "race"]:
        for k, idx in d.groupby(c).indices.items():
            print("   %-20s n=%4d auc %.3f acc %.3f alive %.2f pred %.2f" % (k, len(idx), roc_auc_score(y[idx], p[idx]), ((p[idx] > .5) == y[idx]).mean(), y[idx].mean(), p[idx].mean()))

joblib.dump(fit(np.arange(len(y)), True), "model.joblib", compress=3)
print("saved; alive share", y.mean())
