import os, sys, warnings
os.environ["OMP_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb
sys.path.insert(0, "/srv/b/copper")
from features import make_matrix, label_from_outcome

HERE = "/srv/b/copper"

def fit_models(df, y):
    X, med, cat, cols = make_matrix(df)
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=0.5, max_iter=5000).fit(sc.transform(X), y)
    gb = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                            min_child_samples=30, subsample=0.8, subsample_freq=1,
                            colsample_bytree=0.7, reg_lambda=1.0, n_jobs=1, verbose=-1,
                            random_state=0).fit(X, y)
    return {"scaler": sc, "logreg": lr, "lgbm": gb, "medians": med, "categories": cat, "columns": cols}

def predict_models(bundle, df):
    X, _, _, _ = make_matrix(df, bundle["medians"], bundle["categories"])
    p_lr = bundle["logreg"].predict_proba(bundle["scaler"].transform(X))[:, 1]
    p_gb = bundle["lgbm"].predict_proba(X)[:, 1]
    return (p_lr + p_gb) / 2

if __name__ == "__main__":
    df = pd.read_csv(os.path.join(HERE, "patients.csv"))
    y = label_from_outcome(df)

    # Honest estimate: 5-fold stratified cross-validation of the final recipe.
    oof = np.zeros(len(df))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(df, y):
        b = fit_models(df.iloc[tr], y[tr])
        oof[te] = predict_models(b, df.iloc[te])
    auc = roc_auc_score(y, oof); acc = accuracy_score(y, oof >= 0.5)
    print("CV AUC %.4f acc %.4f brier %.4f" % (auc, acc, brier_score_loss(y, oof)))
    # Per-fold spread
    fold_auc, fold_acc = [], []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(df, y):
        fold_auc.append(roc_auc_score(y[te], oof[te])); fold_acc.append(accuracy_score(y[te], oof[te] >= 0.5))
    print("fold AUC range %.3f-%.3f, fold acc range %.3f-%.3f" % (min(fold_auc), max(fold_auc), min(fold_acc), max(fold_acc)))
    # Calibration by decile
    q = pd.qcut(oof, 10, labels=False, duplicates="drop")
    cal = pd.DataFrame({"pred": oof, "obs": y, "g": q}).groupby("g").mean()
    print(cal.round(3).to_string())
    # Accuracy by 0.5 cut-off for the ones predicted confidently
    conf = np.abs(oof - 0.5) > 0.3
    print("share confident(|p-0.5|>0.3) %.3f acc on them %.3f" % (conf.mean(), accuracy_score(y[conf], oof[conf] >= 0.5)))

    # Holdout check: train on 80%, test on 20%
    rng = np.random.RandomState(1)
    idx = rng.permutation(len(df)); cut = int(0.8 * len(df))
    tr, te = idx[:cut], idx[cut:]
    b = fit_models(df.iloc[tr], y[tr])
    ph = predict_models(b, df.iloc[te])
    print("Holdout 20%% AUC %.4f acc %.4f" % (roc_auc_score(y[te], ph), accuracy_score(y[te], ph >= 0.5)))

    # Final model on all data
    final = fit_models(df, y)
    joblib.dump(final, os.path.join(HERE, "model.joblib"))
    print("saved model.joblib")
