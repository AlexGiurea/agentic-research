"""Tests the model on patients it has not seen, then fits it on everyone and saves it."""
import os
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"
from pathlib import Path
import joblib, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from features import make_features, NUMERIC

HERE = Path(__file__).resolve().parent


def build():
    logit = make_pipeline(
        ColumnTransformer([("n", SimpleImputer(strategy="median", add_indicator=True), NUMERIC)],
                          remainder="passthrough"),
        StandardScaler(), LogisticRegression(C=0.03, max_iter=5000))
    forest = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        RandomForestClassifier(400, min_samples_leaf=5, max_features=0.2, n_jobs=1, random_state=0))
    boost = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.01, num_leaves=15,
                               min_child_samples=40, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.6, reg_lambda=2, n_jobs=1, random_state=0, verbose=-1)
    return [logit, forest, boost]


def predict(models, X):
    return np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)


d = pd.read_csv(HERE / "patients.csv")
X = make_features(d)
y = (d["d.time"] > 182).astype(int).values

groups = {
    "Severity scores (aps, coma score)": ["aps", "scoma"],
    "Type of illness": [c for c in X if c.startswith(("dzgroup", "dzclass"))],
    "Cancer": [c for c in X if c.startswith("ca=")],
    "Age": ["age"],
    "Daily activities (washing, dressing etc.)": ["adlp", "adls"],
    "Do-not-resuscitate order by day 3": ["dnr_by_day3"],
    "Blood tests and urine": ["wblc", "pafi", "alb", "bili", "crea", "sod", "ph", "glucose", "bun", "urine"],
    "Vital signs (blood pressure, pulse, breathing, temperature)": ["meanbp", "hrt", "resp", "temp"],
    "Other illnesses": ["num.co", "diabetes", "dementia"],
    "Days in hospital before joining": ["hday"],
    "Sex": ["sex=female", "sex=male"],
}
rng = np.random.default_rng(0)
scores, oofs, drops = [], [], {g: [] for g in groups}
for seed in range(3):
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(10, shuffle=True, random_state=100 + seed).split(X, y):
        models = [m.fit(X.iloc[tr], y[tr]) for m in build()]
        oof[te] = predict(models, X.iloc[te])
        if seed == 0:
            base = roc_auc_score(y[te], oof[te])
            for g, cols in groups.items():
                Xp = X.iloc[te].copy()
                Xp[cols] = Xp[cols].values[rng.permutation(len(te))]
                drops[g].append(base - roc_auc_score(y[te], predict(models, Xp)))
    oofs.append(oof)
    scores.append((roc_auc_score(y, oof), accuracy_score(y, oof > 0.5), brier_score_loss(y, oof)))
    print("seed", seed, np.round(scores[-1], 4), flush=True)
p = oofs[0]
print("MEAN auc, accuracy, brier", np.mean(scores, 0).round(4), "base rate", y.mean().round(4))
for g in sorted(groups, key=lambda g: -np.mean(drops[g])):
    print(f"importance {g}: {np.mean(drops[g]):.4f}")
bins = np.minimum((p * 10).astype(int), 9)
for b in range(10):
    m = bins == b
    if m.any():
        print(f"said {b*10}-{b*10+10}%: n={m.sum()} average said {p[m].mean():.3f} actually alive {y[m].mean():.3f}")
for name, m in [("sure (<20% or >80%)", (p < .2) | (p > .8)), ("unsure (35-65%)", (p > .35) & (p < .65))]:
    print(name, m.mean().round(3), round(accuracy_score(y[m], p[m] > .5), 3))
for col in ["dzgroup", "sex", "race"]:
    for k, idx in d.groupby(col).indices.items():
        if len(idx) > 30:
            print(col, k, len(idx), "auc", round(roc_auc_score(y[idx], p[idx]), 3), "acc",
                  round(accuracy_score(y[idx], p[idx] > .5), 3), "said", p[idx].mean().round(3), "true", y[idx].mean().round(3))
joblib.dump([m.fit(X, y) for m in build()], HERE / "model.joblib", compress=3)
