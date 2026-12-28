"""5-fold check where no patient is in both the learning and the testing part."""
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, brier_score_loss
from features import read, features, expired
from model import Model

d = read("patients.csv")
y = (d.readmitted == "<30").astype(int).to_numpy()
X = d.drop(columns="readmitted")
folds = list(GroupKFold(5, shuffle=True, random_state=7).split(X, y, d.patient_nbr))
for leaves, trees, C in [(15, 500, 0.02), (7, 700, 0.1), (31, 400, 0.05)]:
    g, l = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in folds:
        g[te], l[te], dead = Model(leaves, trees, C).fit(X.iloc[tr], y[tr]).parts(X.iloc[te])
        g[te][dead] = 0
    dead = expired(features(X)[1])
    for name, w in [("logistic", 0), ("trees", 1), ("blend", 0.6)]:
        p = np.where(dead, 0.001, w * g + (1 - w) * l)
        print(leaves, trees, C, name, "auc %.4f logloss %.5f" % (roc_auc_score(y, p), log_loss(y, p)), flush=True)
    np.save("oof_%d.npy" % leaves, np.where(dead, 0.001, 0.6 * g + 0.4 * l))
