"""The model: average of boosted trees and a logistic regression."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from features import features, expired

class Model:
    def __init__(self, leaves=15, trees=400, C=0.05, w=0.6):
        self.leaves, self.trees, self.C, self.w = leaves, trees, C, w

    def _tree_x(self, num, cat):
        x = num.fillna(self.median).copy()
        for c in cat.columns:
            # blank or unseen or rare value -> -1 (treated as missing)
            x[c] = cat[c].map(self.vocab[c]).fillna(-1).astype(int)
        return x

    def _lin_x(self, num, cat):
        n = num.fillna(self.median)
        n = pd.concat([n, np.log1p(n.clip(lower=0)).add_suffix("_log")], axis=1)
        z = ((n - self.mean) / self.std).clip(-8, 8)
        return sparse.hstack([sparse.csr_matrix(z.to_numpy()), self.onehot.transform(cat)]).tocsr()

    def fit(self, raw, y):
        num, cat = features(raw)
        keep = ~expired(cat)            # people who died cannot come back
        num, cat, y = num[keep], cat[keep], np.asarray(y)[keep]
        self.median = num.median()
        self.vocab = {}
        for c in cat.columns:
            n = cat[c].value_counts()
            self.vocab[c] = {v: i for i, v in enumerate(sorted(v for v in n.index if v and n[v] >= 20))}
        f = num.fillna(self.median)
        f = pd.concat([f, np.log1p(f.clip(lower=0)).add_suffix("_log")], axis=1)
        self.mean, self.std = f.mean(), f.std().replace(0, 1)
        self.onehot = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30).fit(cat)
        self.gbm = lgb.train(
            dict(objective="binary", learning_rate=0.015, num_leaves=self.leaves, min_data_in_leaf=200,
                 feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10,
                 cat_smooth=50, cat_l2=20, min_data_per_group=100, num_threads=1, seed=1, verbosity=-1),
            lgb.Dataset(self._tree_x(num, cat), y, categorical_feature=list(cat.columns)), self.trees)
        self.lr = LogisticRegression(C=self.C, max_iter=3000).fit(self._lin_x(num, cat), y)
        return self

    def parts(self, raw):
        num, cat = features(raw)
        return (self.gbm.predict(self._tree_x(num, cat), num_threads=1),
                self.lr.predict_proba(self._lin_x(num, cat))[:, 1], expired(cat))

    def predict(self, raw):
        g, l, dead = self.parts(raw)
        return np.where(dead, 0.001, self.w * g + (1 - self.w) * l)
