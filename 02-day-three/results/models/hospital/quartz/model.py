import warnings, numpy as np, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')

def fit(X, y):
    logit = make_pipeline(SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True),
                          StandardScaler(), LogisticRegression(C=0.3, max_iter=3000)).fit(X, y)
    # LightGBM mishandles blanks in columns that never had any in training, so fill those with the typical value.
    fill = X.median()[X.notna().all()].to_dict()
    tree = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.02, num_leaves=15, min_child_samples=50, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.7, reg_lambda=5, n_jobs=1, verbose=-1,
                              random_state=0).fit(X.fillna(fill), y)
    return {'logit': logit, 'tree': tree, 'fill': fill, 'columns': list(X.columns)}

def predict(m, X):
    X = X[m['columns']]
    return (m['logit'].predict_proba(X)[:, 1] + m['tree'].predict_proba(X.fillna(m['fill']))[:, 1]) / 2
