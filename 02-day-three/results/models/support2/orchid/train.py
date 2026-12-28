import os, json, warnings
os.environ["OMP_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
from common import encode, labels, DROP_COLS

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "patients.csv"))
y = labels(df).values
X = encode(df)
print("rows", len(df), "alive at 182d", y.mean().round(3))

def make_lr():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.3, max_iter=2000))

def make_gbm():
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                              min_child_samples=40, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.7, reg_lambda=1.0,
                              n_jobs=1, verbose=-1, random_state=0)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
res = {}
for name, mk in [("logistic", make_lr), ("lightgbm", make_gbm)]:
    oof = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        m = mk().fit(X.iloc[tr], y[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    res[name] = dict(auc=roc_auc_score(y, oof),
                     acc=accuracy_score(y, oof >= 0.5),
                     brier=brier_score_loss(y, oof), oof=oof)
    print(name, {k: round(v, 4) for k, v in res[name].items() if k != "oof"})

best = max(res, key=lambda k: res[k]["auc"])
print("best", best)
# Blend check
blend = 0.5 * res["logistic"]["oof"] + 0.5 * res["lightgbm"]["oof"]
print("blend auc", round(roc_auc_score(y, blend), 4), "acc", round(accuracy_score(y, blend >= 0.5), 4))

# Repeat CV with a different split for an honest spread of the chosen model
mk = make_lr if best == "logistic" else make_gbm
aucs, accs = [], []
for seed in [1, 2, 3]:
    sk = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in sk.split(X, y):
        oof[te] = mk().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    aucs.append(roc_auc_score(y, oof)); accs.append(accuracy_score(y, oof >= 0.5))
print("repeat cv auc", np.round(aucs, 4), "acc", np.round(accs, 4))

final = mk().fit(X, y)
joblib.dump({"model": final, "name": best}, os.path.join(HERE, "model.joblib"))

# Simple importance for the report: permutation on the OOF-style holdout split
from sklearn.inspection import permutation_importance
tr, te = next(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y))
hold = mk().fit(X.iloc[tr], y[tr])
pi = permutation_importance(hold, X.iloc[te], y[te], scoring="roc_auc",
                            n_repeats=3, random_state=0, n_jobs=1)
imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
print("TOP IMPORTANCE\n", imp.head(15).round(4).to_string())
imp.to_csv(os.path.join(HERE, "importance.csv"), header=["auc_drop"])

json.dump({"expected_auc": round(float(res[best]["auc"]), 3),
           "expected_accuracy": round(float(res[best]["acc"]), 3)},
          open(os.path.join(HERE, "claim.json"), "w"))
print("saved", best)
