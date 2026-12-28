"""The model: average (on the log-odds scale) of boosted trees and a logistic regression."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from predict import NUM, DIAG, DEAD

LGB = dict(objective="binary", learning_rate=0.03, num_leaves=12, min_child_samples=150, subsample=0.7,
           subsample_freq=1, colsample_bytree=0.25, reg_lambda=20, cat_smooth=50, cat_l2=50,
           min_data_per_group=100, max_cat_threshold=16, n_jobs=1, verbose=-1)
logit = lambda p: np.log(p / (1 - p))
sig = lambda z: 1 / (1 + np.exp(-z))


class Ensemble:
    def __init__(self, medians, trees=450, seeds=3, C=0.03, w=0.7, params=None):
        self.medians, self.trees, self.seeds, self.C, self.w = medians, trees, seeds, C, w
        self.params = {**LGB, **(params or {})}

    def _tree_x(self, X):
        out = {}
        for c in X:
            if c.endswith("_full"):
                continue
            if c in self.levels:
                out[c] = X[c].map(self.levels[c]).fillna(0).astype(int)  # 0 = rare or never seen
            else:
                out[c] = X[c]
        return pd.DataFrame(out)

    def _dicts(self, X):
        num = X[self.num].to_numpy(float)
        num = np.where(np.isin(self.num, self.logged), np.log1p(num), num)
        z = np.clip((num - self.mu) / self.sd, -5, 5)
        cats = [c for c in X if c not in self.num]
        cv = X[cats].to_numpy(str)
        ni = X["number_inpatient"].clip(upper=8).astype(int).to_numpy()
        ne = X["number_emergency"].clip(upper=5).astype(int).to_numpy()
        td = X["time_in_hospital"].clip(upper=14).astype(int).to_numpy()
        ag = X["age"].astype(int).to_numpy()
        ds = X["discharge_disposition_id"].to_numpy(str)
        dg = X[DIAG].to_numpy(str)
        ch = X["diag_1_ch"].to_numpy(str)
        rows = []
        for i in range(len(X)):
            d = dict(zip(self.num, z[i]))
            d.update({f"{c}={v}": 1. for c, v in zip(cats, cv[i])})
            d.update({f"any={v}": 1. for v in dg[i]})
            d[f"ni={ni[i]}"] = d[f"ne={ne[i]}"] = d[f"td={td[i]}"] = d[f"age={ag[i]}"] = 1.
            d[f"dsch={ds[i]}|{ch[i]}"] = d[f"dsni={ds[i]}|{min(ni[i], 3)}"] = 1.
            rows.append(d)
        return rows

    def fit(self, X, y):
        alive = ~X["discharge_disposition_id"].isin(DEAD).to_numpy()
        X, y = X[alive], np.asarray(y)[alive]
        self.num = [c for c in X if pd.api.types.is_numeric_dtype(X[c])]
        self.logged = [c for c in self.num if c not in ("age", "has_weight", "number_diagnoses")]
        n = X[self.num].to_numpy(float)
        n = np.where(np.isin(self.num, self.logged), np.log1p(n), n)
        self.mu, self.sd = n.mean(0), n.std(0) + 1e-9
        self.levels = {}
        for c in X:
            if c not in self.num and not c.endswith("_full"):
                vc = X[c].value_counts()
                self.levels[c] = {v: i + 1 for i, v in enumerate(vc[vc >= 30].index)}
        T = self._tree_x(X)
        self.cols = list(T)
        self.boosters = [lgb.LGBMClassifier(n_estimators=self.trees, random_state=s, **self.params)
                         .fit(T, y, categorical_feature=list(self.levels)).booster_ for s in range(self.seeds)]
        self.vec = DictVectorizer()
        self.lr = LogisticRegression(C=self.C, max_iter=400).fit(self.vec.fit_transform(self._dicts(X)), y)
        return self

    def parts(self, X):
        T = self._tree_x(X)[self.cols]
        a = np.mean([logit(b.predict(T, num_threads=1)) for b in self.boosters], axis=0)
        b = self.lr.decision_function(self.vec.transform(self._dicts(X)))
        return a, b

    def predict(self, X):
        a, b = self.parts(X)
        p = sig(self.w * a + (1 - self.w) * b)
        p[X["discharge_disposition_id"].isin(DEAD).to_numpy()] = 0.0  # died in hospital
        return p
