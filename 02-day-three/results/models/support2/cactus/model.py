"""The model: average of a smooth logistic model and two boosted-tree models."""
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from features import DZ, build

# blood tests etc. that are often not ordered: the tree models may see them as blank
OFTEN_BLANK = ["pafi", "alb", "bili", "ph", "glucose", "bun", "urine"]
# directions fixed in advance: more of these never raises the chance of being alive
WORSE = ["age", "aps", "scoma", "adl", "dnr_before", "dnr_day1_3", "cancer"]
INTER = ["age", "aps", "scoma", "adl", "cancer", "dnr_day1_3"]
DZC = ["dz_" + g for g in DZ]


class SurvivalModel:
    def _fill(self, X, all_cols):
        X = X.copy()
        for c in self.typical.columns:
            if all_cols or c not in OFTEN_BLANK:
                X[c] = X[c].fillna(pd.Series(X[DZC].values @ self.typical[c].values, index=X.index))
        return X

    def _smooth_inputs(self, X):
        W = self._fill(X, True)
        o = {g + ":" + c: W[g] * (W[c] - self.mid[c]) / self.sd[c] for g in DZC for c in INTER}
        return pd.concat([W, pd.DataFrame(o, index=W.index)], axis=1)

    def fit(self, df, y):
        self.prior = df.dzgroup.value_counts(normalize=True).to_dict()
        X = build(df, self.prior)
        cols = [c for c in X if c not in DZC]
        self.typical = pd.DataFrame({c: [X.loc[X[g] == 1, c].agg("mean" if c in ("cancer", "male") else "median")
                                         for g in DZC] for c in cols}, index=DZC)
        self.mid, self.sd = X.median(), X.std()
        T = self._fill(X, False)
        mono = [-1 if c in WORSE else 0 for c in T]
        W = self._smooth_inputs(X)
        inter = [c for c in W if ":" in c]
        self.smooth = make_pipeline(
            ColumnTransformer([("s", SplineTransformer(n_knots=5, knots="quantile", extrapolation="constant"), list(X)),
                               ("i", "passthrough", inter)]),
            StandardScaler(), LogisticRegression(C=.01, max_iter=3000)).fit(W, y)
        self.lgb = lgb.LGBMClassifier(n_estimators=500, learning_rate=.02, num_leaves=8, min_child_samples=40,
                                      subsample=.7, subsample_freq=1, colsample_bytree=.35, reg_lambda=10,
                                      monotone_constraints=mono, n_jobs=1, verbose=-1, random_state=1).fit(T.values, y)
        self.xgb = xgb.XGBClassifier(n_estimators=450, learning_rate=.025, max_depth=4, min_child_weight=8,
                                     subsample=.7, colsample_bytree=.35, reg_lambda=10,
                                     monotone_constraints=tuple(mono), n_jobs=1, random_state=1).fit(T.values, y)
        return self

    def predict(self, df):
        X = build(df, self.prior)
        T = self._fill(X, False).values
        p = (self.smooth.predict_proba(self._smooth_inputs(X))[:, 1]
             + self.lgb.predict_proba(T)[:, 1] + self.xgb.predict_proba(T)[:, 1]) / 3
        return np.clip(p, 0.001, 0.999)
