"""Rebuilds model.json from patients.csv:  python3 train.py"""
import json
import warnings

import lightgbm as lgb
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from features import CATEGORIES, make_features, fill_blanks

warnings.filterwarnings("ignore", category=FutureWarning)


def fit(df):
    y = (df["d.time"] > 182).astype(int).to_numpy()   # alive after six months
    X = make_features(df)
    # typical values, used for blank cells in columns that are (almost) never blank in training
    fill = {c: float(X[c].median()) for c in X.columns if "=" not in c and X[c].isna().mean() < 0.05}
    for c, levels in CATEGORIES.items():
        for level in levels:
            fill[f"{c}={level}"] = float(X[f"{c}={level}"].mean())
    X = fill_blanks(X, fill)
    imp = SimpleImputer(strategy="median", add_indicator=True)
    A = imp.fit_transform(X.to_numpy())
    sc = StandardScaler().fit(A)
    lr = LogisticRegression(C=0.1, max_iter=5000).fit(sc.transform(A), y)
    gb = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.01, num_leaves=15, min_child_samples=30,
                            subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=2,
                            n_jobs=1, verbose=-1, random_state=0).fit(X.to_numpy(), y)
    return {"columns": list(X.columns), "fill": fill,
            "logistic": {"median": imp.statistics_.tolist(), "indicator": imp.indicator_.features_.tolist(),
                         "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
                         "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])},
            "lightgbm": gb.booster_.model_to_string()}


if __name__ == "__main__":
    with open("model.json", "w") as f:
        json.dump(fit(pd.read_csv("patients.csv")), f)
    print("saved model.json")
