"""The model: the average of three different methods (used by train.py and predict.py)."""
import numpy as np
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.preprocessing import StandardScaler

HORIZONS = (30, 90, 182, 365, 730)


# Tests that are often not done: "was it done?" is itself useful to the model. Rarely blank
# columns get no such flag, because a flag learned from one or two patients gives wild results.
OFTEN_BLANK = ['pafi', 'alb', 'bili', 'ph', 'glucose', 'bun', 'urine', 'adlp', 'adls']


def _all_columns(X):
    return list(X.columns)


def _imp():
    """Fill a blank with the typical (middle) value, and flag the often-blank tests."""
    return ColumnTransformer([
        ('filled', SimpleImputer(strategy='median'), _all_columns),
        ('blank', MissingIndicator(features='all'), OFTEN_BLANK),
    ])


def fit(X, days):
    """X: features. days: days of follow-up for each training patient."""
    y = (days > 182).astype(int)
    alive_at = np.column_stack([(days > h).astype(float) for h in HORIZONS])
    logit = make_pipeline(_imp(), StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)).fit(X, y)
    forest = make_pipeline(_imp(), RandomForestRegressor(
        n_estimators=300, min_samples_leaf=6, max_features=0.25, random_state=0, n_jobs=1)).fit(X, alive_at)
    boost = make_pipeline(_imp(), xgb.XGBClassifier(
        n_estimators=500, learning_rate=0.012, max_depth=4, min_child_weight=8, subsample=0.8,
        colsample_bytree=0.6, reg_lambda=3, n_jobs=1)).fit(X, y)
    return {'logit': logit, 'forest': forest, 'boost': boost, 'columns': list(X.columns)}


def predict(m, X):
    X = X[m['columns']]
    a = m['logit'].predict_proba(X)[:, 1]
    b = m['forest'].predict(X)[:, HORIZONS.index(182)]
    c = m['boost'].predict_proba(X)[:, 1]
    return np.clip((a + b + c) / 3, 0, 1)
