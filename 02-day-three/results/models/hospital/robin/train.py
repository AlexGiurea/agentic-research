"""Train and check the 6-month survival model. Run: python3 train.py"""
import warnings
warnings.filterwarnings("ignore")
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict import CAT, LOG_RAW, NUM_RAW, make_features
import os
HERE = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(os.path.join(HERE, "patients.csv"))
dd = (pd.to_datetime(df.death_date) - pd.to_datetime(df.arrival_date)).dt.days
# Label: 1 = alive at 182 days (no death, or death after day 182).
y = pd.Series((dd.isna() | (dd > 182)).astype(int).values)
print("rows", len(y), "alive at 182 d:", round(y.mean(), 3))
print("min follow-up of patients with no death date (days):",
      (pd.to_datetime(df.last_news_date) - pd.to_datetime(df.arrival_date)).dt.days[dd.isna()].min())

X = make_features(df)
NUM = [c for c in X.columns if c not in CAT]


def build():
    pre = ColumnTransformer([
        ("n", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), NUM),
        ("c", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                            OneHotEncoder(handle_unknown="ignore")), CAT)])
    return make_pipeline(pre, LogisticRegression(C=0.2, max_iter=5000))


skf = StratifiedKFold(5, shuffle=True, random_state=1)
p = cross_val_predict(build(), X, y, cv=skf, method="predict_proba")[:, 1]
print(f"5-fold CV: AUC {roc_auc_score(y, p):.4f} acc@0.5 {accuracy_score(y, p >= 0.5):.4f} brier {brier_score_loss(y, p):.4f}")

tr = pd.to_datetime(df.arrival_date) < "2023-01-01"
m_t = build().fit(X[tr], y[tr])
pt = m_t.predict_proba(X[~tr])[:, 1]
print(f"Time split (train arrivals <2023, test 2023-24, n={int((~tr).sum())}): AUC {roc_auc_score(y[~tr], pt):.4f} acc@0.5 {accuracy_score(y[~tr], pt >= 0.5):.4f}")

# Holdout for permutation importance
Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.3, random_state=7, stratify=y)
mh = build().fit(Xa, ya)
print("holdout AUC", round(roc_auc_score(yb, mh.predict_proba(Xb)[:, 1]), 4))
rng = np.random.RandomState(0)
drops = {}
base = roc_auc_score(yb, mh.predict_proba(Xb)[:, 1])
for c in NUM + CAT:
    scores = []
    for _ in range(5):
        Xp = Xb.copy()
        Xp[c] = rng.permutation(Xp[c].values)
        scores.append(base - roc_auc_score(yb, mh.predict_proba(Xp)[:, 1]))
    drops[c] = np.mean(scores)
print("Permutation importance (AUC drop when the factor is shuffled):")
for k, v in sorted(drops.items(), key=lambda kv: -kv[1]):
    print(f"  {k:22s} {v:.4f}")

final = build().fit(X, y)
joblib.dump(final, os.path.join(HERE, "model.joblib"))
# Standardised-direction table for numeric features (per +1 SD of the raw value)
lr = final.named_steps["logisticregression"]
names = final.named_steps["columntransformer"].get_feature_names_out()
coef = dict(zip(names, lr.coef_[0]))
print("Coefficients (log-odds of being alive, per +1 SD for numeric, vs reference for categories):")
for k in sorted(coef, key=lambda k: -abs(coef[k]))[:40]:
    print(f"  {k:45s} {coef[k]:+.3f}")
