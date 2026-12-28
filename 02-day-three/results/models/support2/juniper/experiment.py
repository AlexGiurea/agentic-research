import os
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import feat  # noqa: E402

df = pd.read_csv(os.path.join(HERE, "patients.csv"))
X = feat.build(df)
y = feat.label_alive_6m(df)
print("rows", len(df), "features", X.shape[1], "alive6m rate", y.mean().round(3))


def make_lr():
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(C=0.5, max_iter=2000),
    )


def make_lgb():
    return lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.03, num_leaves=15,
        min_child_samples=40, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0, n_jobs=1, verbose=-1,
        random_state=0,
    )


models = {"logistic": make_lr, "lightgbm": make_lgb}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = {k: np.zeros(len(y)) for k in models}
for tr, te in skf.split(X, y):
    for name, mk in models.items():
        m = mk()
        m.fit(X.iloc[tr], y[tr])
        oof[name][te] = m.predict_proba(X.iloc[te])[:, 1]

for name, p in oof.items():
    print(f"{name:9s} AUC {roc_auc_score(y, p):.4f}  acc@0.5 {accuracy_score(y, p >= 0.5):.4f}  brier {brier_score_loss(y, p):.4f}")
ens = (oof["logistic"] + oof["lightgbm"]) / 2
print(f"blend     AUC {roc_auc_score(y, ens):.4f}  acc@0.5 {accuracy_score(y, ens >= 0.5):.4f}  brier {brier_score_loss(y, ens):.4f}")
np.save(os.path.join(HERE, "oof_blend.npy"), ens)
np.save(os.path.join(HERE, "oof_y.npy"), y)
