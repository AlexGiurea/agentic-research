"""The model: an average of three different methods (boosted trees, logistic curves, random trees)."""
import numpy as np
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

# Directions that make medical sense are enforced: +1 raises, -1 lowers the chance of survival.
DIRECTION = {"age": -1, "scoma": -1, "aps": -1, "num.co": -1, "adl": -1, "adls": -1, "adlp": -1,
             "cancer": -1, "bili": -1, "dnr_by_day3": -1, "dementia": -1, "alb": 1}


class Model:
    def fit(self, X, y):
        cont = [c for c in X if X[c].nunique() > 5]
        flag = [c for c in X if c not in cont]
        curves = ColumnTransformer([
            ("cont", make_pipeline(SimpleImputer(strategy="median"),
                                   SplineTransformer(n_knots=5, knots="quantile", extrapolation="constant"),
                                   StandardScaler()), cont),
            ("flag", make_pipeline(SimpleImputer(strategy="most_frequent"), StandardScaler()), flag)])
        self.linear = make_pipeline(curves, LogisticRegression(C=0.02, max_iter=2000)).fit(X, y)
        self.random_trees = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            ExtraTreesClassifier(400, min_samples_leaf=5, max_features=0.3, n_jobs=1, random_state=0)).fit(X, y)
        self.boosted = [lgb.LGBMClassifier(
            n_estimators=500, learning_rate=0.02, num_leaves=8, min_child_samples=40, subsample=0.7,
            subsample_freq=1, colsample_bytree=0.3, reg_lambda=5, n_jobs=1, verbose=-1, random_state=s,
            monotone_constraints=[DIRECTION.get(c, 0) for c in X]).fit(X, y) for s in range(5)]
        return self

    def predict(self, X):
        b = np.mean([m.predict_proba(X)[:, 1] for m in self.boosted], axis=0)
        return 0.5 * b + 0.25 * self.linear.predict_proba(X)[:, 1] + 0.25 * self.random_trees.predict_proba(X)[:, 1]
