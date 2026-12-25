"""Rebuilds model.pkl from patients.csv and prints the honest test results."""
import pickle, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from survival_features import features
from survival_model import Blend

d = pd.read_csv("patients.csv")
days, died = d["d.time"].to_numpy(), d["death"].to_numpy()
y = (days > 182).astype(int)
inputs = d.drop(columns=["death", "d.time"])
X = features(inputs)
GROUPS = {"illness (type, cancer spread)": ["dzgroup", "dzclass", "ca"], "dnr": ["dnr", "dnrday"], "age": ["age"], "coma": ["scoma"],
          "aps severity": ["aps"], "daily activities": ["adlp", "adls", "adlsc"], "kidneys": ["crea", "bun", "urine"], "liver bili": ["bili"],
          "vitals": ["meanbp", "hrt", "resp", "temp"], "lungs/ph": ["pafi", "ph"], "albumin": ["alb"], "days in hospital first": ["hday"],
          "other illnesses": ["num.co", "diabetes", "dementia"], "blood": ["wblc", "sod", "glucose"], "sex": ["sex"], "race": ["race"], "income/edu": ["income", "edu"]}
rng = np.random.default_rng(0)
oof, drops = np.zeros(len(d)), {k: [] for k in GROUPS}
for a, b in StratifiedKFold(10, shuffle=True, random_state=2024).split(X, y):
    m = Blend().fit(X.iloc[a], days[a], died[a])
    oof[b] = m.score(X.iloc[b])
    base = roc_auc_score(y[b], oof[b])
    for k, cs in GROUPS.items():
        s = inputs.iloc[b].reset_index(drop=True).copy()
        s[cs] = s[cs].iloc[rng.permutation(len(s))].to_numpy()
        drops[k].append(base - roc_auc_score(y[b], m.score(features(s))))
p = np.zeros(len(d))
for a, b in StratifiedKFold(10, shuffle=True, random_state=1).split(X, y):
    p[b] = LogisticRegression(C=1e6).fit(oof[a, None], y[a]).predict_proba(oof[b, None])[:, 1]
print("AUC %.4f accuracy %.4f brier %.4f" % (roc_auc_score(y, p), ((p >= .5) == y).mean(), brier_score_loss(y, p)))
bt = [(lambda i: (roc_auc_score(y[i], p[i]), ((p[i] >= .5) == y[i]).mean()))(rng.integers(0, len(y), len(y))) for _ in range(300)]
print("95% range", np.percentile(bt, [2.5, 97.5], axis=0).round(4).tolist())
print("Permutation AUC drop:"); print(pd.Series({k: np.mean(v) for k, v in drops.items()}).sort_values(ascending=False).round(4))
print(pd.DataFrame(dict(said=p, happened=y)).groupby(pd.cut(p, np.linspace(0, 1, 11))).agg(said=("said", "mean"), happened=("happened", "mean"), n=("said", "size")).round(3))
for c in ["dzgroup", "sex", "race"]:
    print(pd.DataFrame([(g, len(i), roc_auc_score(y[i], p[i]), ((p[i] >= .5) == y[i]).mean(), p[i].mean(), y[i].mean()) for g, i in d.groupby(c).indices.items()],
                       columns=[c, "n", "auc", "acc", "said", "happened"]).round(3))
r = lambda s: print(pd.Series(y).groupby(s).agg(["mean", "size"]).round(3))
r(pd.cut(d.age, [0, 45, 55, 65, 75, 85, 120])); r(pd.cut(d.adlsc, [-1, 0, 2, 4, 7])); r(pd.cut(d.scoma, [-1, 0, 25, 50, 100])); r(pd.qcut(d.aps, 5)); r(pd.cut(d.bili, [0, 2, 5, 99])); r(pd.cut(d.crea, [0, 1.5, 3, 99])); r(pd.cut(d.hday, [0, 1, 7, 14, 200]))

final = Blend().fit(X, days, died)
cal = LogisticRegression(C=1e6).fit(oof[:, None], y)
final.a, final.b = float(cal.intercept_[0]), float(cal.coef_[0, 0])
pickle.dump(final, open("model.pkl", "wb"))
