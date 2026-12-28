"""Fit the 6-month survival model on patients.csv and save it to model.pkl.
Run once: python3 train.py   (uses 1 CPU core, takes well under a minute)."""
import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from predict import build_features  # noqa: E402

C = 0.5


def make_model():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         StandardScaler(),
                         LogisticRegression(alpha=1.0 / C, max_iter=5000))


def main():
    raw = pd.read_csv(os.path.join(HERE, "patients.csv"))
    dates = pd.to_datetime(raw["death_date"], errors="coerce")
    days_to_death = (dates - pd.to_datetime(raw["arrival_date"])).dt.days
    # 1 = alive 182 days after arrival. Every patient with no death date was
    # last heard from more than 182 days after arrival, so no one is censored.
    y = (~(days_to_death <= 182)).astype(int).values
    X = build_features(raw)

    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    oof = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        m = make_model().fit(X.iloc[tr], y[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    print("5-fold CV  AUC %.4f  accuracy %.4f  brier %.4f" % (
        roc_auc_score(y, oof), accuracy_score(y, oof > 0.5), brier_score_loss(y, oof)))

    order = np.argsort(pd.to_datetime(raw["arrival_date"]).values, kind="stable")
    cut = int(0.8 * len(y))
    tr, te = order[:cut], order[cut:]
    m = make_model().fit(X.iloc[tr], y[tr])
    p = m.predict_proba(X.iloc[te])[:, 1]
    print("Time split (train earliest 80%%, test latest 20%%)  AUC %.4f  accuracy %.4f  brier %.4f" % (
        roc_auc_score(y[te], p), accuracy_score(y[te], p > 0.5), brier_score_loss(y[te], p)))
    print("Base rate alive at 6 months: %.3f" % y.mean())

    final = make_model().fit(X, y)
    with open(os.path.join(HERE, "model.pkl"), "wb") as f:
        pickle.dump(final, f)
    coef = pd.Series(final[-1].coef_[0][:X.shape[1]], index=X.columns)
    print(coef.reindex(coef.abs().sort_values(ascending=False).index).head(20).round(3).to_string())


if __name__ == "__main__":
    main()
