import os, sys, json
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from predict import build_features

df = pd.read_csv(os.path.join(HERE, "patients.csv"), low_memory=False)
# Label: alive at 182 days. Every row has either a death within 182 days or follow-up beyond it.
dead_by_182 = (df["death"] == 1) & (df["d.time"] <= 182)
y = (~dead_by_182).astype(int).values
X = build_features(df)
print("n", len(y), "alive rate", y.mean().round(3), "features", X.shape[1])

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)

def lgb_model(params=None):
    p = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_child_samples=40,
             feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
             n_estimators=400, verbose=-1, n_jobs=1, random_state=0)
    if params: p.update(params)
    return lgb.LGBMClassifier(**p)

def lr_model():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))

def cv_score(make, Xa, ya):
    skf = StratifiedKFold(5, shuffle=True, random_state=1)
    oof = np.zeros(len(ya))
    for a, b in skf.split(Xa, ya):
        m = make(); m.fit(Xa.iloc[a], ya[a]); oof[b] = m.predict_proba(Xa.iloc[b])[:, 1]
    return roc_auc_score(ya, oof), accuracy_score(ya, oof >= 0.5), brier_score_loss(ya, oof)

results = {}
for name, mk in [
    ("lr", lr_model),
    ("lgb_default", lambda: lgb_model()),
    ("lgb_small", lambda: lgb_model(dict(n_estimators=250, learning_rate=0.02, num_leaves=7, min_child_samples=80))),
    ("lgb_deeper", lambda: lgb_model(dict(n_estimators=600, learning_rate=0.02, num_leaves=31, min_child_samples=30))),
]:
    auc, acc, br = cv_score(mk, Xtr, ytr)
    results[name] = dict(auc=round(auc, 4), acc=round(acc, 4), brier=round(br, 4))
    print(name, results[name], flush=True)

best = max(results, key=lambda k: results[k]["auc"])
print("best on CV (train split only):", best)
