"""Train the 30-day readmission model on patients.csv and save model files here.

Run once:  python3 train.py
Writes: model.txt, features.json, claim.json, scratch/metrics.json
"""
import json
import os

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
from sklearn.model_selection import train_test_split

import predict as P

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.path.join(HERE, "scratch")
os.makedirs(SCRATCH, exist_ok=True)

SEED = 0
PARAMS = dict(
    objective="binary",
    learning_rate=0.03,
    num_leaves=31,
    min_data_in_leaf=60,
    feature_fraction=0.7,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=5.0,
    num_threads=1,
    seed=SEED,
    verbose=-1,
)


def main():
    raw = P.load_raw(os.path.join(HERE, "patients.csv"))
    y = (raw["readmitted"].str.strip() == "<30").astype(int).values

    # Vocabulary of category values, learned from the data (fixed for prediction).
    vocab = {}
    for c in P.CAT_COLS:
        vals = raw[c] if c in raw else pd.Series([], dtype=str)
        if c.startswith("diag_chapter_"):
            vals = raw[c.replace("diag_chapter_", "diag_")].map(P.diag_group)
        vocab[c] = sorted({str(v).strip() for v in vals if str(v).strip() not in ("", "nan")})
    X = P.build_features(raw, vocab)

    idx = np.arange(len(X))
    tr_idx, te_idx = train_test_split(idx, test_size=0.2, random_state=SEED, stratify=y)
    tr_idx, va_idx = train_test_split(tr_idx, test_size=0.125, random_state=SEED, stratify=y[tr_idx])

    cat_idx = [P.FEATURES.index(c) for c in P.CAT_COLS]
    dtr = lgb.Dataset(X.values[tr_idx], y[tr_idx], feature_name=P.FEATURES, categorical_feature=cat_idx, free_raw_data=False)
    dva = lgb.Dataset(X.values[va_idx], y[va_idx], reference=dtr, categorical_feature=cat_idx)
    booster = lgb.train(PARAMS, dtr, num_boost_round=3000, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(150, verbose=False)])
    best = booster.best_iteration

    p_te = booster.predict(X.values[te_idx], num_iteration=best, num_threads=1)
    yt = y[te_idx]
    auc = roc_auc_score(yt, p_te)
    acc = accuracy_score(yt, p_te >= 0.5)
    base_acc = 1 - yt.mean()
    brier = brier_score_loss(yt, p_te)

    # Calibration by risk decile on held-out data.
    dec = pd.qcut(p_te, 10, labels=False, duplicates="drop")
    calib = pd.DataFrame({"pred": p_te, "obs": yt, "dec": dec}).groupby("dec").agg(
        mean_pred=("pred", "mean"), observed=("obs", "mean"), n=("obs", "size"))
    top = calib.iloc[-1]
    bottom = calib.iloc[0]

    # Accuracy and recall at 50% cut-off, and AUC by sub-group (fairness check).
    pos = yt == 1
    recall50 = float((p_te[pos] >= 0.5).mean())
    prec50 = float(yt[p_te >= 0.5].mean()) if (p_te >= 0.5).any() else float("nan")
    groups = {}
    for name, col in [("gender", "gender"), ("race", "race"), ("age", "age")]:
        g = raw.iloc[te_idx][col].values
        rows = {}
        for lvl in sorted(set(g)):
            m = g == lvl
            if m.sum() >= 200 and 0 < yt[m].sum() < m.sum():
                rows[lvl or "(blank)"] = {"n": int(m.sum()), "auc": round(float(roc_auc_score(yt[m], p_te[m])), 3)}
        groups[name] = rows

    # Refit on all rows with the chosen number of trees.
    full = lgb.Dataset(X.values, y, feature_name=P.FEATURES, categorical_feature=cat_idx)
    final = lgb.train(PARAMS, full, num_boost_round=int(best * 1.1))
    final.save_model(os.path.join(HERE, "model.txt"))

    with open(os.path.join(HERE, "features.json"), "w", encoding="utf-8") as f:
        json.dump({"vocab": vocab, "features": P.FEATURES}, f)

    # Importance (gain share) for the plain-English report.
    gain = final.feature_importance(importance_type="gain")
    imp = pd.Series(gain, index=P.FEATURES)
    imp = (imp / imp.sum()).sort_values(ascending=False)

    # Honest expectations: slightly below the held-out test values.
    claim = {
        "expected_auc": round(float(auc) - 0.01, 3),
        "expected_accuracy": round(float(acc) - 0.01, 3),
    }
    with open(os.path.join(HERE, "claim.json"), "w", encoding="utf-8") as f:
        json.dump(claim, f, indent=2)

    metrics = {
        "rows": int(len(X)), "positives_rate": float(y.mean()), "best_iter": int(best),
        "test_rows": int(len(te_idx)), "test_auc": float(auc), "test_accuracy_at_0.5": float(acc),
        "majority_baseline_accuracy": float(base_acc), "test_brier": float(brier),
        "recall_at_0.5": recall50, "precision_at_0.5": prec50,
        "calibration_deciles": calib.reset_index().to_dict(orient="records"),
        "subgroup_auc": groups,
        "importance_top25": imp.head(25).round(4).to_dict(),
    }
    with open(os.path.join(SCRATCH, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=float)

    print(json.dumps({k: metrics[k] for k in metrics if k not in ("calibration_deciles", "importance_top25", "subgroup_auc")}, indent=2, default=float))
    print(calib.round(3))
    print(json.dumps(groups, indent=1))
    print(claim)
    print(imp.head(25).round(4))


if __name__ == "__main__":
    main()
