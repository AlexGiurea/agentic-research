import os, sys, warnings
os.environ['OMP_NUM_THREADS'] = '1'
warnings.filterwarnings('ignore')
sys.path.insert(0, '/srv/b/cliff')
import numpy as np, pandas as pd
from features import load_raw, make_features, make_label
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
import lightgbm as lgb

df = load_raw('/srv/b/cliff/patients.csv')
y, usable = make_label(df)
df = df[usable].reset_index(drop=True); y = y[usable].reset_index(drop=True)
X = make_features(df)
skf = StratifiedKFold(5, shuffle=True, random_state=1)

def ev(name, est, Xm):
    p = cross_val_predict(est, Xm, y, cv=skf, method='predict_proba')[:, 1]
    print(f'{name:34s} AUC {roc_auc_score(y,p):.4f} acc {accuracy_score(y,p>=0.5):.4f} brier {brier_score_loss(y,p):.4f}')
    return p

for C in [0.05, 0.2, 0.5, 2.0]:
    ev(f'logit C={C}', make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(), LogisticRegression(C=C, max_iter=3000)), X)
# add a gentle non-linearity on age and key labs
ev('lgbm shallow', lgb.LGBMClassifier(n_estimators=400, learning_rate=0.02, num_leaves=7, min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, n_jobs=1, verbose=-1, random_state=0), X)
# coefficients of the chosen logit model
m = make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(), LogisticRegression(C=0.2, max_iter=3000)).fit(X, y)
cols = list(X.columns) + [f'missing:{c}' for c in X.columns[X.isna().any()]]
coef = pd.Series(m[-1].coef_[0], index=cols).sort_values(key=abs, ascending=False)
print(coef.round(3).to_string())
