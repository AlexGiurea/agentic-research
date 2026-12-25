#!/usr/bin/env python3
"""Train and evaluate the 6-month survival model. Run once: python3 train.py"""
import json
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from predict import featurize, LABEL_COLS  # noqa: E402

LR_C = 0.5
LGB_PARAMS = dict(n_estimators=600, learning_rate=0.01, num_leaves=7, min_child_samples=60,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=2.0,
                  n_jobs=1, verbose=-1, random_state=0)


def make_lr():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=LR_C, max_iter=5000))


def make_lgb():
    return lgb.LGBMClassifier(**LGB_PARAMS)


def main():
    raw = pd.read_csv(os.path.join(HERE, "patients.csv"), dtype=str).replace({"": np.nan})
    # 1 = alive at 182 days. Dead before day 182 -> 0; otherwise alive at day 182 -> 1.
    # (Every patient in the file has either a death or follow-up >= 182 days, so no row is unlabeled.)
    d_time = pd.to_numeric(raw["d.time"], errors="coerce")
    death = pd.to_numeric(raw["death"], errors="coerce")
    y = ((death == 0) | (d_time >= 182)).astype(int).values
    X = featurize(raw)
    cols = list(X.columns)

    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    oof_lr, oof_gb = np.zeros(len(y)), np.zeros(len(y))
    fold_auc = []
    for tr, te in skf.split(X, y):
        lr = make_lr().fit(X.iloc[tr].values, y[tr])
        gb = make_lgb().fit(X.iloc[tr], y[tr])
        oof_lr[te] = lr.predict_proba(X.iloc[te].values)[:, 1]
        oof_gb[te] = gb.predict_proba(X.iloc[te])[:, 1]
        ens_te = (oof_lr[te] + oof_gb[te]) / 2
        fold_auc.append(roc_auc_score(y[te], ens_te))
    ens = (oof_lr + oof_gb) / 2

    metrics = {
        "n_patients": int(len(y)),
        "alive_rate": float(y.mean()),
        "cv_auc_ensemble": float(roc_auc_score(y, ens)),
        "cv_auc_fold_min": float(min(fold_auc)),
        "cv_auc_fold_max": float(max(fold_auc)),
        "cv_accuracy_at_0.5": float(accuracy_score(y, ens >= 0.5)),
        "cv_accuracy_at_0.5_logreg": float(accuracy_score(y, oof_lr >= 0.5)),
        "cv_accuracy_at_0.5_lgb": float(accuracy_score(y, oof_gb >= 0.5)),
        "cv_auc_logreg": float(roc_auc_score(y, oof_lr)),
        "cv_auc_lgb": float(roc_auc_score(y, oof_gb)),
        "cv_brier": float(brier_score_loss(y, ens)),
        "baseline_accuracy_always_majority": float(max(y.mean(), 1 - y.mean())),
    }
    # Calibration by decile of predicted risk (out-of-fold)
    bins = pd.qcut(ens, 10, labels=False, duplicates="drop")
    cal = pd.DataFrame({"pred": ens, "obs": y, "bin": bins}).groupby("bin").mean()
    metrics["calibration_deciles"] = [
        {"mean_pred": round(float(r.pred), 3), "observed_alive": round(float(r.obs), 3)}
        for _, r in cal.iterrows()]
    # Accuracy and AUC by a simple subgroup check
    for name, mask in {"age_65_plus": X["age"] >= 65, "age_under_65": X["age"] < 65}.items():
        m = mask.values
        metrics[f"cv_auc_{name}"] = float(roc_auc_score(y[m], ens[m]))
        metrics[f"cv_accuracy_{name}"] = float(accuracy_score(y[m], ens[m] >= 0.5))

    # Final models on all patients
    lr_final = make_lr().fit(X.values, y)
    gb_final = make_lgb().fit(X, y)
    # Permutation-free importance: LightGBM gain share, top 12
    imp = pd.Series(gb_final.booster_.feature_importance("gain"), index=cols)
    imp = (imp / imp.sum()).sort_values(ascending=False)
    metrics["top_features_lgb_gain_share"] = {k: round(float(v), 3) for k, v in imp.head(12).items()}

    with open(os.path.join(HERE, "model.pkl"), "wb") as f:
        pickle.dump({"columns": cols, "logreg": lr_final, "lgb": gb_final}, f)
    with open(os.path.join(HERE, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("calibration_deciles",)}, indent=2))


if __name__ == "__main__":
    main()
