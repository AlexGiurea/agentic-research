import sys; sys.path.insert(0,'/srv/b/linden')
import pickle, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
import lightgbm as lgb
raw = pd.read_csv('/srv/b/linden/patients.csv')
y_all = make_target(raw); m = y_all >= 0
X = load_features('/srv/b/linden/patients.csv')[m].reset_index(drop=True); y = y_all[m]
lr = make_pipeline(ColumnTransformer([
        ('num', make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler()), NUM),
        ('cat', OneHotEncoder(handle_unknown='ignore'), CAT)]),
      LogisticRegression(C=0.5, max_iter=2000))
lr.fit(X, y)
lg = make_pipeline(ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), CAT)], remainder='passthrough'),
      lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, n_jobs=1, verbose=-1, random_state=0))
lg.fit(X, y)
# the LightGBM pipeline receives numeric columns after remainder passthrough; column order = CAT (one-hot) then NUM
with open('/srv/b/linden/model.pkl','wb') as f:
    pickle.dump({'lr': lr, 'lgb': lg}, f)
print('saved', len(y))
