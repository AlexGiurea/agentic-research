import os
import sys
import pickle
import warnings

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import feat  # noqa: E402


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


df = pd.read_csv(os.path.join(HERE, "patients.csv"))
X = feat.build(df)
y = feat.label_alive_6m(df)
lr = make_lr().fit(X, y)
gb = make_lgb().fit(X, y)
with open(os.path.join(HERE, "models.pkl"), "wb") as f:
    pickle.dump({"logistic": lr, "lightgbm": gb, "columns": list(X.columns)}, f)
print("saved models.pkl with", X.shape[1], "features")
