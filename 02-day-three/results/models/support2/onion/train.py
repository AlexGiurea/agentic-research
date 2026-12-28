#!/usr/bin/env python3
"""Train and test the six-month survival model. Writes model.pkl and prints results.

Outcome: alive at 182 days = 1 unless (death == 1 and d.time <= 182).
Every patient in the file has either a known death date or follow-up past
182 days, so no patient needs to be dropped for that reason.
"""
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import predict as P  # noqa: E402

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)


def label(df):
    death = pd.to_numeric(df["death"])
    dtime = pd.to_numeric(df["d.time"])
    return 1 - ((death == 1) & (dtime <= 182)).astype(int).to_numpy()


def fit_stats(raw):
    clip, median, miss = {}, {}, []
    for c in P.NUM_COLS:
        x = pd.to_numeric(raw[c], errors="coerce").astype(float)
        lo, hi = x.quantile(0.005), x.quantile(0.995)
        clip[c] = (lo, hi)
        xc = x.clip(lo, hi)
        median[c] = float(xc.median())
        if x.isna().any():
            miss.append(c)
    stats = {"clip": clip, "median": median, "miss_cols": miss, "columns": None}
    stats["columns"] = list(P.prep_df(raw.iloc[:5], stats).columns)
    return stats


def fit_bundle(raw, y, c_lr=0.1, weight_lr=0.5):
    stats = fit_stats(raw)
    X = P.prep(raw, stats)
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=c_lr, max_iter=5000))
    lr.fit(X, y)
    gb = LGBMClassifier(
        n_estimators=400, learning_rate=0.02, num_leaves=15, min_child_samples=40,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
        n_jobs=1, random_state=SEED, verbose=-1,
    )
    gb.fit(X, y)
    return {"stats": stats, "lr": lr, "gb": gb, "weight_lr": weight_lr}


def scores(bundle, raw):
    X = P.prep(raw, bundle["stats"])
    p_lr = bundle["lr"].predict_proba(X)[:, 1]
    p_gb = bundle["gb"].predict_proba(X)[:, 1]
    return p_lr, p_gb


def report(name, y, p):
    return (f"{name:12s} AUC={roc_auc_score(y, p):.4f}  "
            f"acc@0.5={accuracy_score(y, (p >= 0.5).astype(int)):.4f}  "
            f"Brier={brier_score_loss(y, p):.4f}")


def main():
    raw = pd.read_csv(os.path.join(HERE, "patients.csv"), dtype=str)
    y = label(raw)
    print("rows", len(raw), "alive at 182d", y.mean().round(4))

    idx = np.arange(len(raw))
    tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
    raw_tr, raw_te = raw.iloc[tr].reset_index(drop=True), raw.iloc[te].reset_index(drop=True)
    y_tr, y_te = y[tr], y[te]

    # Holdout test: fit on 80%, score the untouched 20%.
    b = fit_bundle(raw_tr, y_tr)
    p_lr, p_gb = scores(b, raw_te)
    print("HOLDOUT (20%%, n=%d)" % len(te))
    print(report("logistic", y_te, p_lr))
    print(report("lightgbm", y_te, p_gb))
    for w in [0.3, 0.5, 0.7]:
        print(report(f"blend w={w}", y_te, w * p_lr + (1 - w) * p_gb))

    # 5-fold CV on all rows for a steadier estimate of the chosen blend.
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    aucs, accs, briers = [], [], []
    oof = np.zeros(len(raw))
    for a, bidx in skf.split(raw, y):
        bb = fit_bundle(raw.iloc[a].reset_index(drop=True), y[a])
        pl, pg = scores(bb, raw.iloc[bidx].reset_index(drop=True))
        p = 0.5 * pl + 0.5 * pg
        oof[bidx] = p
        aucs.append(roc_auc_score(y[bidx], p))
        accs.append(accuracy_score(y[bidx], (p >= 0.5).astype(int)))
        briers.append(brier_score_loss(y[bidx], p))
    print("5-FOLD CV blend 0.5: AUC %.4f +- %.4f, acc@0.5 %.4f +- %.4f, Brier %.4f" % (
        np.mean(aucs), np.std(aucs), np.mean(accs), np.std(accs), np.mean(briers)))
    print("OOF overall: AUC %.4f acc@0.5 %.4f" % (roc_auc_score(y, oof),
                                                  accuracy_score(y, (oof >= 0.5).astype(int))))
    # Calibration by decile of predicted risk (out-of-fold).
    dec = pd.qcut(oof, 10, labels=False, duplicates="drop")
    cal = pd.DataFrame({"pred": oof, "obs": y, "dec": dec}).groupby("dec").mean()
    print("CALIBRATION (OOF, by decile)\n", cal.round(3).to_string())

    # Final model: fit on all rows and save.
    final = fit_bundle(raw, y)
    with open(os.path.join(HERE, "model.pkl"), "wb") as f:
        pickle.dump(final, f)
    print("saved model.pkl")

    # Which factors matter: logistic coefficients (standardized) and lightgbm gain.
    cols = final["stats"]["columns"]
    coef = final["lr"].named_steps["logisticregression"].coef_[0]
    co = pd.Series(coef, index=cols).sort_values()
    print("LOGISTIC COEF top + (helps survival):\n", co.tail(10).round(3).to_string())
    print("LOGISTIC COEF top - (hurts survival):\n", co.head(10).round(3).to_string())
    gain = pd.Series(final["gb"].booster_.feature_importance("gain"), index=cols).sort_values(ascending=False)
    print("LIGHTGBM gain top 15:\n", (gain / gain.sum()).head(15).round(3).to_string())


if __name__ == "__main__":
    main()
