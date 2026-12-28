"""The model: four different methods, averaged, then converted to a percentage."""
import numpy as np
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.svm import SVC
from survival_features import NUM

CONT = [c for c in NUM if c not in ("diabetes", "dementia", "dnrday")]
TREE = dict(learning_rate=.02, max_depth=3, subsample=.7, colsample_bytree=.35, min_child_weight=5, reg_lambda=5, n_jobs=1)


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def linear(cols):
    rest = [c for c in cols if c not in CONT]
    return make_pipeline(ColumnTransformer([
        ("curve", make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SplineTransformer(
            n_knots=5, knots="quantile", extrapolation="constant", include_bias=False)), CONT),
        ("flag", SimpleImputer(strategy="constant", fill_value=0), rest),
        ("line", SimpleImputer(strategy="median", add_indicator=True), CONT)]),
        StandardScaler(), LogisticRegression(C=.002, max_iter=2000))


class Blend:
    def fit(self, X, days, died, seed=0):
        self.cols = list(X.columns)
        y = (days > 182).astype(int)
        # columns (almost) always filled in: use a typical value if blank
        self.fill = X.median()[X.isna().mean() < .05]
        Xt = X.fillna(self.fill)
        self.lin = linear(self.cols).fit(X, y)
        self.svm = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SVC(C=.5, gamma=.004)).fit(X, y)
        self.xgb = [xgb.XGBClassifier(n_estimators=600, random_state=seed + i, **TREE).fit(Xt, y) for i in range(3)]
        self.cox = xgb.XGBRegressor(objective="survival:cox", n_estimators=500, random_state=seed, **TREE).fit(
            Xt, np.where(died == 1, days, -days))
        P = self.parts(X)
        self.mu, self.sd = P.mean(0), P.std(0)
        self.a, self.b = 0.0, 1.0
        return self

    def parts(self, X):
        X = X[self.cols]
        F = X.fillna(self.fill)
        return np.column_stack([logit(self.lin.predict_proba(X)[:, 1]), self.svm.decision_function(X),
                                np.mean([logit(m.predict_proba(F)[:, 1]) for m in self.xgb], 0),
                                -self.cox.predict(F, output_margin=True)])

    def score(self, X):
        return ((self.parts(X) - self.mu) / self.sd).mean(1)

    def predict(self, X):
        return np.clip(1 / (1 + np.exp(-(self.a + self.b * self.score(X)))), .01, .99)
