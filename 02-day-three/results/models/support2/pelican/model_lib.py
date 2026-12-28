"""Shared code: turns the spreadsheet into model inputs, and defines the models."""
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, SplineTransformer, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
import lightgbm as lgb

NUM = ['age','num.co','edu','scoma','aps','hday','diabetes','dementia','dnrday','meanbp','wblc','hrt',
       'resp','temp','pafi','alb','bili','crea','sod','ph','glucose','bun','urine','adlp','adls','adlsc']
CATS = {'sex':['female','male'],
        'dzgroup':['ARF/MOSF w/Sepsis','CHF','COPD','Cirrhosis','Colon Cancer','Coma','Lung Cancer','MOSF w/Malig'],
        'dzclass':['ARF/MOSF','COPD/CHF/Cirrhosis','Cancer','Coma'],
        'ca':['no','yes','metastatic'],
        'dnr':['no dnr','dnr after sadm','dnr before sadm']}
DZ2CLASS = {'ARF/MOSF w/Sepsis':'ARF/MOSF','MOSF w/Malig':'ARF/MOSF','CHF':'COPD/CHF/Cirrhosis','COPD':'COPD/CHF/Cirrhosis',
            'Cirrhosis':'COPD/CHF/Cirrhosis','Colon Cancer':'Cancer','Lung Cancer':'Cancer','Coma':'Coma'}

def features(d):
    """Never uses 'death' or 'd.time' (those are the outcome). Row by row: no use of other rows.
    Race and income are deliberately left out: they added nothing to accuracy."""
    X = pd.DataFrame(index=d.index)
    for c in NUM:
        X[c] = (pd.to_numeric(d[c], errors='coerce') if c in d else pd.Series(np.nan, index=d.index)).astype(float)
    X = X.replace([np.inf,-np.inf], np.nan)
    for c in ['meanbp','hrt','resp']:      # a zero here is a missing reading, not a real one
        X[c] = X[c].where(X[c] > 0)
    s = {c:(d[c] if c in d else pd.Series(np.nan, index=d.index)).astype(object).where(lambda v: v.notna(), '').astype(str).str.strip() for c in CATS}
    s['dzclass'] = s['dzclass'].where(s['dzclass'] != '', s['dzgroup'].map(DZ2CLASS).fillna(''))
    for c, levels in CATS.items():
        for i, l in enumerate(levels):
            X[f'{c}={l}'] = (s[c] == l).astype(float)
        if c in ('ca','dnr','dzgroup'):
            X[c+'_code'] = s[c].map({l:i for i,l in enumerate(levels)}).astype(float)
    X.loc[(X['dnr=no dnr'] == 1), 'dnrday'] = np.nan
    return X

SPL = ['age','aps','meanbp','hrt','resp','temp','wblc','crea','sod','adlsc','hday','pafi','alb','bili','ph','scoma','num.co']
LIN = ['edu','diabetes','dementia','adlp','adls','glucose','bun','urine']
MISS = ['adlp','adls','edu','pafi','ph','alb','bili','glucose']
LOG = ['bili','crea','wblc','hday','pafi','bun','glucose']

class Prep:
    def fit(self, X, y=None):
        self.oh = [c for c in X if '=' in c]
        Z = self._z(X); self.lo = Z.quantile(.005); self.hi = Z.quantile(.995); self.med = Z.median()
        Z = self._fill(Z)
        self.sp = SplineTransformer(n_knots=4, degree=3, knots='quantile', extrapolation='linear')
        self.spcols = [c for c in SPL if Z[c].nunique() > 20]
        self.sp.fit(Z[self.spcols]); self.sc = StandardScaler().fit(self._cat(X, Z)); return self
    def _z(self, X):
        Z = X[SPL+LIN].copy()
        for c in LOG: Z[c] = np.log(Z[c].clip(lower=.05))
        return Z
    def _fill(self, Z): return Z.clip(self.lo, self.hi, axis=1).fillna(self.med)
    def _cat(self, X, Z):
        M = X[MISS].isna().astype(float).values
        age = ((Z['age']-62)/15).values[:,None]; aps = ((Z['aps']-38)/20).values[:,None]
        dz = X[[c for c in self.oh if c.startswith('dzclass=')]].values
        return np.hstack([self.sp.transform(Z[self.spcols]), Z.values, X[self.oh].values, M, dz*age, dz*aps])
    def transform(self, X): return self.sc.transform(self._cat(X, self._fill(self._z(X))))
    def get_params(self, deep=True): return {}
    def set_params(self, **k): return self
    def fit_transform(self, X, y=None): return self.fit(X).transform(X)

def make_models(seed=0, C=.01):
    from sklearn.pipeline import Pipeline
    return {
     'logistic': Pipeline([('p',Prep()),('m',LogisticRegression(C=C, max_iter=2000))]),
     'boosting': lgb.LGBMClassifier(n_estimators=450, learning_rate=.02, num_leaves=8, min_child_samples=40,
                    subsample=.7, subsample_freq=1, colsample_bytree=.3, reg_lambda=10, random_state=seed, n_jobs=1, verbose=-1),
     'forest': make_pipeline(SimpleImputer(strategy='median', add_indicator=True),
                    ExtraTreesClassifier(500, min_samples_leaf=5, max_features=.3, random_state=seed, n_jobs=1)),
    }
