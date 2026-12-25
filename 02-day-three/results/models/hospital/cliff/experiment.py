import os, sys, warnings
os.environ['OMP_NUM_THREADS'] = '1'
warnings.filterwarnings('ignore')
sys.path.insert(0, '/srv/b/cliff')
import numpy as np, pandas as pd
from features import load_raw, make_features, make_label
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import lightgbm as lgb

df = load_raw('/srv/b/cliff/patients.csv')
y, usable = make_label(df)
df = df[usable].reset_index(drop=True); y = y[usable].reset_index(drop=True)
X = make_features(df)

def lgbm():
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                              min_child_samples=40, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, reg_lambda=1.0, n_jobs=1, verbose=-1, random_state=0)
def logit():
    return make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(),
                         LogisticRegression(C=0.5, max_iter=2000))

def report(name, mk, Xa, ya, Xb=None, yb=None):
    skf = StratifiedKFold(5, shuffle=True, random_state=1)
    aucs, accs = [], []
    oof = np.zeros(len(ya))
    for tr, te in skf.split(Xa, ya):
        m = mk().fit(Xa.iloc[tr], ya.iloc[tr])
        p = m.predict_proba(Xa.iloc[te])[:, 1]; oof[te] = p
        aucs.append(roc_auc_score(ya.iloc[te], p)); accs.append(accuracy_score(ya.iloc[te], p >= 0.5))
    print(f'{name:28s} CV AUC {np.mean(aucs):.4f} +-{np.std(aucs):.4f}  acc {np.mean(accs):.4f}  brier {brier_score_loss(ya, oof):.4f}')
    if Xb is not None:
        m = mk().fit(Xa, ya); p = m.predict_proba(Xb)[:, 1]
        print(f'{"  temporal holdout":28s} AUC {roc_auc_score(yb, p):.4f}  acc {accuracy_score(yb, p>=0.5):.4f}')

cut = pd.Timestamp('2023-01-01')
tr = (df.arrival_date < cut).values; te = ~tr
print('train', tr.sum(), 'test', te.sum(), 'test rate', y[te].mean().round(3))
for name, mk in [('lgbm', lgbm), ('logit', logit)]:
    report(name, mk, X, y, X[te], y[te])
    report(name + ' (temporal train)', mk, X[tr], y[tr], X[te], y[te])
