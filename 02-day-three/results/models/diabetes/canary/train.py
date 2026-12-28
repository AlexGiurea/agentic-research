"""Train the 30-day readmission model and measure it honestly.

Patients (patient_nbr) are split into a 20% test group and an 80% train group, so
no patient appears on both sides. Tuning uses 5-fold CV grouped by patient on the
train group only. The test group is scored once, at the end.
Run: python3 train.py   (writes model.txt and levels.json next to this file)
"""
import json
import os

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss, log_loss
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

import predict as P

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "patients.csv")
PARAMS = dict(
    objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=100,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
    cat_smooth=20, min_data_per_group=100, num_threads=1, verbose=-1, seed=7,
)


def build_levels(raw):
    levels = {}
    for c in P.ID_CAT_COLS:
        vals = raw[c].map(P._norm_id).dropna()
        levels[c] = sorted(vals.unique().tolist())
    for c in P.CAT_COLS:
        vals = raw[c].map(P._clean).dropna()
        levels[c] = sorted(vals.unique().tolist())
    return levels


def report(name, y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    print(f"{name}: AUC={roc_auc_score(y, p):.4f} logloss={log_loss(y, p):.4f} "
          f"Brier={brier_score_loss(y, p):.4f} acc@0.5={accuracy_score(y, p >= 0.5):.4f} "
          f"base_rate={y.mean():.4f} mean_pred={p.mean():.4f}")


def main():
    raw = pd.read_csv(SRC, dtype=str, keep_default_na=False, na_values=[])
    y_all = (raw["readmitted"].str.strip() == "<30").astype(int).values
    groups = raw["patient_nbr"].values
    levels = build_levels(raw)
    X_all = P.build_features(raw, levels)
    cat_idx = P.categorical_feature_indices(list(X_all.columns))
    print("rows:", len(raw), "patients:", len(set(groups)), "positive rate:", round(y_all.mean(), 4))

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=11)
    tr, te = next(gss.split(X_all, y_all, groups))

    Xtr, ytr, gtr = X_all.iloc[tr].values, y_all[tr], groups[tr]
    Xte, yte = X_all.iloc[te].values, y_all[te]

    # Grouped 5-fold CV on the train group to pick the number of trees
    best_iters, oof = [], np.zeros(len(ytr))
    for k, (a, b) in enumerate(GroupKFold(n_splits=5).split(Xtr, ytr, gtr)):
        dtr = lgb.Dataset(Xtr[a], ytr[a], categorical_feature=cat_idx, free_raw_data=False)
        dva = lgb.Dataset(Xtr[b], ytr[b], categorical_feature=cat_idx, reference=dtr)
        m = lgb.train(PARAMS, dtr, num_boost_round=2000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        best_iters.append(m.best_iteration)
        oof[b] = m.predict(Xtr[b], num_iteration=m.best_iteration)
        print(f"fold {k}: best_iter={m.best_iteration} AUC={roc_auc_score(ytr[b], oof[b]):.4f}")
    n_rounds = int(np.mean(best_iters) * 1.1)
    report("CV (train group, out-of-fold)", ytr, oof)
    print("rounds used:", n_rounds)

    # Baseline: logistic regression on the same features (imputed, scaled)
    lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                       LogisticRegression(max_iter=1000))
    lr.fit(Xtr, ytr)
    p_lr = lr.predict_proba(Xte)[:, 1]
    report("TEST logistic regression baseline", yte, p_lr)

    # Final model on the train group, scored once on the test group
    dtr = lgb.Dataset(Xtr, ytr, categorical_feature=cat_idx)
    m_tr = lgb.train(PARAMS, dtr, num_boost_round=n_rounds)
    p_te = m_tr.predict(Xte)
    report("TEST LightGBM", yte, p_te)
    print("TEST AUC 95% CI (bootstrap by patient):", end=" ")
    rng = np.random.default_rng(0)
    te_groups = groups[te]
    uniq = np.unique(te_groups)
    idx_by_g = pd.Series(np.arange(len(te_groups))).groupby(te_groups).apply(np.array)
    aucs = []
    for _ in range(200):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ii = np.concatenate([idx_by_g[g] for g in pick])
        if len(np.unique(yte[ii])) == 2:
            aucs.append(roc_auc_score(yte[ii], p_te[ii]))
    print(f"[{np.percentile(aucs, 2.5):.4f}, {np.percentile(aucs, 97.5):.4f}]")

    # Calibration by decile on test
    dec = pd.qcut(p_te, 10, labels=False, duplicates="drop")
    cal = pd.DataFrame({"pred": p_te, "obs": yte, "d": dec}).groupby("d").mean()
    print("calibration by decile (pred vs observed):")
    print(cal.round(4).to_string())
    # Accuracy at the best cut-off on test (for information only)
    ths = np.linspace(0.05, 0.6, 56)
    accs = [accuracy_score(yte, p_te >= t) for t in ths]
    print("best accuracy on test over cut-offs:", round(max(accs), 4), "at", round(ths[int(np.argmax(accs))], 3))
    print("share of test rows predicted >=0.5:", round(float((p_te >= 0.5).mean()), 4))
    print("majority-class accuracy on test:", round(1 - yte.mean(), 4))

    # Final model on all rows
    dall = lgb.Dataset(X_all.values, y_all, categorical_feature=cat_idx)
    m_all = lgb.train(PARAMS, dall, num_boost_round=n_rounds)
    m_all.save_model(os.path.join(HERE, "model.txt"))
    with open(os.path.join(HERE, "levels.json"), "w") as f:
        json.dump(levels, f)
    print("saved model.txt and levels.json")

    # Summary numbers for claim.json (test group, model trained on train group only)
    res = {
        "auc_test": round(float(roc_auc_score(yte, p_te)), 4),
        "acc_test_at_0.5": round(float(accuracy_score(yte, p_te >= 0.5)), 4),
        "auc_cv": round(float(roc_auc_score(ytr, oof)), 4),
        "auc_lr_test": round(float(roc_auc_score(yte, p_lr)), 4),
        "rounds": n_rounds,
    }
    print(json.dumps(res))


if __name__ == "__main__":
    main()
