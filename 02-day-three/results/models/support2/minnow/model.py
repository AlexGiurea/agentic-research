"""Shared code: how the spreadsheet is turned into numbers and how the three models are combined."""
import numpy as np, pandas as pd

CATS = {'sex': ['female', 'male'],
        'dzgroup': ['ARF/MOSF w/Sepsis', 'CHF', 'COPD', 'Cirrhosis', 'Colon Cancer', 'Coma', 'Lung Cancer', 'MOSF w/Malig'],
        'dzclass': ['ARF/MOSF', 'COPD/CHF/Cirrhosis', 'Cancer', 'Coma'],
        'income': ['under $11k', '$11-$25k', '$25-$50k', '>$50k'],
        'race': ['white', 'black', 'hispanic', 'other', 'asian'],
        'ca': ['no', 'yes', 'metastatic']}
# Only things known by about day 3. Outcomes, bills, length of stay, later care decisions are left out.
NUMS = ['age', 'num.co', 'edu', 'scoma', 'aps', 'hday', 'diabetes', 'dementia', 'meanbp', 'wblc', 'hrt',
        'resp', 'temp', 'pafi', 'alb', 'bili', 'crea', 'sod', 'ph', 'glucose', 'bun', 'urine', 'adlp', 'adls', 'adlsc']
EDGES = [0, 14, 30, 60, 100, 182]


def features(d):
    out = {}
    for c in NUMS:
        out[c] = pd.to_numeric(d[c], errors='coerce') if c in d else np.full(len(d), np.nan)
    for c, levels in CATS.items():
        v = d[c].astype(str).str.strip().str.lower() if c in d else pd.Series('', index=d.index)
        for i, level in enumerate(levels):
            out[f'{c}_{i}'] = (v == level.lower()).astype(float)
    return pd.DataFrame(out, index=d.index).astype(float).replace([np.inf, -np.inf], np.nan)


class Ensemble:
    def fit(self, X, days, died):
        from sklearn.compose import ColumnTransformer
        from sklearn.pipeline import make_pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler, SplineTransformer
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        import lightgbm as lgb
        y = (~((died == 1) & (days <= 182))).astype(int)
        # Items almost always recorded: if one is blank, use the typical value (the models never learned "blank" for these).
        self.typical = X.median()[X.isna().mean() < 0.05]
        self.typical['ca_0'] = 1.0
        X = self._fill(X)
        cont = [c for c in X.columns if X[c].nunique() > 10]
        pre = ColumnTransformer([
            ('all', make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler()), list(X.columns)),
            ('curves', make_pipeline(SimpleImputer(strategy='median'), SplineTransformer(n_knots=5, knots='quantile')), cont)])
        self.logit = make_pipeline(pre, LogisticRegression(C=0.03, max_iter=5000)).fit(X, y)
        self.forest = make_pipeline(SimpleImputer(strategy='constant', fill_value=-999, keep_empty_features=True),
                                    RandomForestClassifier(300, min_samples_leaf=5, max_features=0.2, n_jobs=1, random_state=0)).fit(X, y)
        # Third model: chance of dying in each time window, using when each person died.
        rows, dead = [], []
        for j, (a, b) in enumerate(zip(EDGES[:-1], EDGES[1:])):
            at_risk = days > a
            rows.append(X[at_risk].assign(period=j))
            dead.append(((days <= b) & (died == 1))[at_risk].astype(int))
        self.hazard = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.01, num_leaves=15, min_child_samples=80,
                                         subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=5,
                                         n_jobs=1, random_state=0, verbose=-1).fit(pd.concat(rows), np.concatenate(dead))
        return self

    def _fill(self, X):
        X = X.copy()
        no_ca = X[['ca_0', 'ca_1', 'ca_2']].sum(axis=1) == 0   # blank cancer field -> "no"
        X.loc[no_ca, 'ca_0'] = 1.0
        return X.fillna(self.typical.drop('ca_0').to_dict())

    def predict(self, X):
        X = self._fill(X)
        alive = np.ones(len(X))
        for j in range(len(EDGES) - 1):
            alive *= 1 - self.hazard.predict_proba(X.assign(period=j), num_threads=1)[:, 1]
        return (self.logit.predict_proba(X)[:, 1] + self.forest.predict_proba(X)[:, 1] + alive) / 3
