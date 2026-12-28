import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
import lightgbm as lgb
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from predict import build_features

df = pd.read_csv(os.path.join(HERE, "patients.csv"), low_memory=False)
y = (~((df["death"] == 1) & (df["d.time"] <= 182))).astype(int).values
X = build_features(df)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
P = dict(objective="binary", learning_rate=0.02, num_leaves=7, min_child_samples=80,
         feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
         n_estimators=250, verbose=-1, n_jobs=1, random_state=0)

# Honest held-out estimate: model trained on 80%, scored on untouched 20%.
m = lgb.LGBMClassifier(**P).fit(Xtr, ytr)
pte = m.predict_proba(Xte)[:, 1]
auc = roc_auc_score(yte, pte); acc = accuracy_score(yte, pte >= 0.5); br = brier_score_loss(yte, pte)
print("holdout auc", round(auc, 4), "acc", round(acc, 4), "brier", round(br, 4))
dec = pd.qcut(pte, 10, labels=False, duplicates="drop")
cal = pd.DataFrame({"pred": pte, "obs": yte, "d": dec}).groupby("d").mean().round(3)
print(cal.to_string())
print("majority baseline acc", round(max(yte.mean(), 1 - yte.mean()), 4))
for name, mask in [("age>=80", Xte["age"].values >= 80), ("age<80", Xte["age"].values < 80),
                   ("dzgroup=Coma", Xte["dzgroup=Coma"].values == 1)]:
    print(name, "n", int(mask.sum()), "auc", round(roc_auc_score(yte[mask], pte[mask]), 4),
          "acc", round(accuracy_score(yte[mask], pte[mask] >= 0.5), 4))

mf = lgb.LGBMClassifier(**P).fit(X, y)
mf.booster_.save_model(os.path.join(HERE, "model_lgb.txt"))
json.dump({"expected_auc": round(auc, 3), "expected_accuracy": round(acc, 3)},
          open(os.path.join(HERE, "claim.json"), "w"))
print("saved")
