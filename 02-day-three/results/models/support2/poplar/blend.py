import itertools, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, log_loss
o = np.load("oof.npy"); y = (pd.read_csv("patients.csv")["d.time"] > 182).astype(int).values
names = ["logistic","logistic_q","svm","forest","extratrees","lightgbm","xgboost","histgb"]
r = []
for k in (2,3,4,5):
    for c in itertools.combinations(range(8), k):
        ps = o[list(c)].mean(0)
        r.append((np.mean([roc_auc_score(y,p) for p in ps]), np.mean([((p>.5)==y).mean() for p in ps]),
                  np.mean([log_loss(y,p) for p in ps]), [names[i] for i in c]))
for x in sorted(r, reverse=True)[:8]: print(x)
