import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
from sklearn.ensemble import HistGradientBoostingClassifier
import lightgbm as lgb
sys.path.insert(0, "/srv/b/copper")
from features import make_matrix, label_from_outcome

df = pd.read_csv("/srv/b/copper/patients.csv")
y = label_from_outcome(df)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

def fit_predict(name, tr, te):
    Xtr, med, cat, cols = make_matrix(tr)
    Xte, _, _, _ = make_matrix(te, med, cat)
    ytr = y[tr.index]
    if name == "logreg":
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler().fit(Xtr)
        m = LogisticRegression(C=0.5, max_iter=5000).fit(sc.transform(Xtr), ytr)
        return m.predict_proba(sc.transform(Xte))[:, 1]
    if name == "lgbm":
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                               min_child_samples=30, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.7, reg_lambda=1.0, n_jobs=1, verbose=-1,
                               random_state=0)
        m.fit(Xtr, ytr)
        return m.predict_proba(Xte)[:, 1]
    raise ValueError(name)

names = sys.argv[1:] or ["logreg", "lgbm"]
res = {n: [] for n in names}
oof = {n: np.zeros(len(df)) for n in names}
t0 = time.time()
for tr_idx, te_idx in skf.split(df, y):
    tr, te = df.iloc[tr_idx], df.iloc[te_idx]
    for n in names:
        p = fit_predict(n, tr, te)
        oof[n][te_idx] = p
for n in names:
    p = oof[n]
    print(n, "AUC %.4f  acc@0.5 %.4f  brier %.4f" % (roc_auc_score(y, p), accuracy_score(y, p >= 0.5), brier_score_loss(y, p)))
ens = np.mean([oof[n] for n in names], axis=0)
print("mean-ensemble AUC %.4f acc %.4f" % (roc_auc_score(y, ens), accuracy_score(y, ens >= 0.5)))
print("time", round(time.time() - t0, 1))
