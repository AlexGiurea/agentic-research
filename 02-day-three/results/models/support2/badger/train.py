"""Checks the model on patients held back from training, then trains the final model on everyone.
Run from this folder:  python3 train.py"""
import joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from features import make_features


def models():
    return [
        make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                      StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)),
        make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                      RandomForestClassifier(400, min_samples_leaf=5, max_features=0.2, n_jobs=1, random_state=0)),
        LGBMClassifier(n_estimators=400, learning_rate=0.01, num_leaves=15, min_child_samples=40, subsample=0.8,
                       subsample_freq=1, colsample_bytree=0.7, reg_lambda=2, n_jobs=1, verbose=-1),
        XGBClassifier(n_estimators=400, learning_rate=0.015, max_depth=4, min_child_weight=5, subsample=0.8,
                      colsample_bytree=0.7, reg_lambda=3, n_jobs=1),
    ]


def fit(idx):
    """Train on the given rows plus a copy with 30% of cells blanked, so gaps in new patients are handled sensibly."""
    X_all = make_features(d.iloc[idx])
    fill = X_all.median()[[c for c in X_all if X_all[c].isna().mean() < 0.05]]  # facts that are rarely missing
    blank = d.iloc[idx].mask(np.random.default_rng(1).random((len(idx), d.shape[1])) < 0.3)
    Xt = pd.concat([X_all, make_features(blank)]).fillna(fill)
    yt = np.r_[y[idx], y[idx]]
    return {"fill": fill, "models": [m.fit(Xt, yt) for m in models()]}


def predict(fitted, X):
    return np.mean([m.predict_proba(X.fillna(fitted["fill"]))[:, 1] for m in fitted["models"]], axis=0)


d = pd.read_csv("patients.csv")
X = make_features(d)
y = (d["d.time"] > 182).astype(int).values   # no patient was lost to follow-up before day 182
dev, test = train_test_split(np.arange(len(d)), test_size=0.2, stratify=y, random_state=2024)
fitted = fit(dev)
p, t = predict(fitted, X.iloc[test]), y[test]
print(f"held-out n={len(t)} auc={roc_auc_score(t,p):.4f} acc={accuracy_score(t,p>=.5):.4f} brier={brier_score_loss(t,p):.4f} base={max(t.mean(),1-t.mean()):.4f}")
rng = np.random.default_rng(0)
boot = [(roc_auc_score(t[i], p[i]), accuracy_score(t[i], p[i] >= .5)) for i in (rng.integers(0, len(t), len(t)) for _ in range(1000))]
print("95% range auc, acc:", np.percentile(boot, [2.5, 97.5], axis=0).round(3).tolist())
band = pd.cut(p, [0, .2, .4, .6, .8, 1])
print(pd.DataFrame({"band": band, "said": p, "alive": t}).groupby("band", observed=False).agg(n=("alive", "size"), said=("said", "mean"), alive=("alive", "mean")).round(3))
for name, mask in [("dzclass", d.dzclass.iloc[test].values)]:
    for g in np.unique(mask):
        k = mask == g
        print(g, k.sum(), "auc", round(roc_auc_score(t[k], p[k]), 3), "acc", round(accuracy_score(t[k], p[k] >= .5), 3), "alive", round(t[k].mean(), 2))
for frac in (0.2, 0.5):
    blank = d.iloc[test].mask(rng.random((len(test), d.shape[1])) < frac)
    q = predict(fitted, make_features(blank))
    print(f"{frac:.0%} of cells blank: auc={roc_auc_score(t,q):.3f} acc={accuracy_score(t,q>=.5):.3f}")
# which facts matter: drop in AUC when one is shuffled
base = roc_auc_score(t, p)
groups = {c: [c] for c in ["age", "scoma", "aps", "meanbp", "bili", "crea", "num.co", "hrt", "resp", "temp", "pafi", "alb", "wblc", "sod", "ph", "bun", "urine", "glucose", "hday", "adlsc", "dnr_by_day3"]}
groups["illness type / cancer"] = [c for c in X if c.startswith(("dzgroup_", "dzclass_", "ca_"))]
imp = {}
for name, cols in groups.items():
    Z = X.iloc[test].copy()
    Z[cols] = Z[cols].values[rng.permutation(len(Z))]
    imp[name] = base - roc_auc_score(t, predict(fitted, Z))
print(pd.Series(imp).sort_values(ascending=False).head(10).round(4))

joblib.dump(fit(np.arange(len(d))), "model.joblib", compress=3)
