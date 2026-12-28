"""Rebuilds model.joblib from patients.csv and prints the honest accuracy checks.
Run:  python3 train.py"""
import joblib, numpy as np, pandas as pd
import lightgbm as lgb, xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from features import make_features

def models():
    fill = lambda: SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    return [
        make_pipeline(fill(), StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)),
        make_pipeline(fill(), RandomForestClassifier(600, min_samples_leaf=4, max_features=0.2, n_jobs=1, random_state=0)),
        lgb.LGBMClassifier(n_estimators=600, learning_rate=0.01, num_leaves=15, min_child_samples=40, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.6, reg_lambda=2, n_jobs=1, verbose=-1, random_state=0),
        xgb.XGBClassifier(n_estimators=600, learning_rate=0.01, max_depth=4, min_child_weight=5, subsample=0.8,
                          colsample_bytree=0.6, reg_lambda=2, n_jobs=1, random_state=0),
    ]

def fit(raw, y):
    """Trains on the rows as they are, plus two copies with cells blanked at random (15% and 50%),
    so that the model copes sensibly when a new patient has empty cells."""
    copies = [raw]
    for seed, rate in ((1, 0.15), (2, 0.5)):
        rng = np.random.default_rng(seed)
        copies.append(raw.mask(pd.DataFrame(rng.random(raw.shape) < rate, index=raw.index, columns=raw.columns)))
    X = pd.concat([make_features(c) for c in copies])
    return [m.fit(X, np.tile(y, len(copies))) for m in models()]

def predict(fitted, X):
    return np.mean([m.predict_proba(X)[:, 1] for m in fitted], axis=0)

if __name__ == "__main__":
    d = pd.read_csv("patients.csv")
    y = (d["d.time"] > 182).astype(int).values
    X = make_features(d)
    tr, te = train_test_split(np.arange(len(d)), test_size=0.2, stratify=y, random_state=2024)
    p = predict(fit(d.iloc[tr], y[tr]), X.iloc[te])
    t = y[te]
    print("held-out patients", len(te), "alive", t.mean())
    print("auc", roc_auc_score(t, p), "accuracy", accuracy_score(t, p > .5), "brier", brier_score_loss(t, p))
    rng = np.random.default_rng(0)
    boot = [(roc_auc_score(t[i], p[i]), accuracy_score(t[i], p[i] > .5)) for i in (rng.integers(0, len(t), len(t)) for _ in range(2000))]
    print("95% ranges (auc, accuracy)", np.percentile(boot, [2.5, 97.5], axis=0).tolist())
    print(pd.DataFrame({"band": pd.cut(p, [0, .2, .4, .6, .8, 1]), "said": p, "happened": t}).groupby("band", observed=True).agg(
        n=("said", "size"), said=("said", "mean"), happened=("happened", "mean")))
    for g in ["dzgroup"]:
        for name, idx in d.iloc[te].reset_index(drop=True).groupby(g).indices.items():
            print(f"{name:20s} n={len(idx)} alive={t[idx].mean():.2f} acc={accuracy_score(t[idx], p[idx] > .5):.2f} auc={roc_auc_score(t[idx], p[idx]):.2f}")
    joblib.dump(fit(d, y), "model.joblib", compress=3)
