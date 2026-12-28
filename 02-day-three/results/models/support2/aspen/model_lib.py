"""Shared code: turns a patient spreadsheet into model inputs (used by train.py and predict.py)."""
import numpy as np, pandas as pd

# Everything here is known by day 3 after study entry. Deliberately NOT used because they
# are only known later (or are the answer itself): death, hospdead, slos, d.time, charges,
# totcst, totmcst, avtisst (averaged over days 3-25), sfdm2 (measured at 2 months) and any
# do-not-resuscitate order written after day 3. Race and income are left out on purpose.
NUM = ['age','num.co','edu','scoma','aps','hday','diabetes','dementia','meanbp','wblc','hrt',
       'resp','temp','pafi','alb','bili','crea','sod','ph','glucose','bun','urine','adlp','adls','adlsc']
CATS = {'dzgroup':['ARF/MOSF w/Sepsis','CHF','COPD','Cirrhosis','Colon Cancer','Coma','Lung Cancer','MOSF w/Malig'],
        'ca':['no','yes','metastatic'], 'sex':['female','male']}
CLASS_OF = {'ARF/MOSF w/Sepsis':'ARF/MOSF','MOSF w/Malig':'ARF/MOSF','CHF':'COPD/CHF/Cirrhosis',
            'COPD':'COPD/CHF/Cirrhosis','Cirrhosis':'COPD/CHF/Cirrhosis','Colon Cancer':'Cancer',
            'Lung Cancer':'Cancer','Coma':'Coma'}
LOG = ['wblc','bili','crea','glucose','bun','urine','hday','pafi']
KNOTS = ['age','scoma','aps','meanbp','hrt','resp','temp','pafi','alb','bili','crea','sod','ph','bun','urine','adlsc','wblc','glucose']

def _num(df, c):
    if c not in df: return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[c], errors='coerce').astype(float).replace([np.inf,-np.inf], np.nan)

def _txt(df, c):
    if c not in df: return pd.Series([None]*len(df), index=df.index, dtype=object)
    return df[c].astype(object).where(df[c].notna(), None).map(lambda v: None if v is None else str(v).strip())

def features(df):
    X = pd.DataFrame(index=df.index)
    for c in NUM: X[c] = _num(df, c)
    # if the combined activity score is blank, fall back to the surrogate's / patient's own score
    X['adlsc'] = X['adlsc'].fillna(X['adls']).fillna(X['adlp'])
    for c, levels in CATS.items():
        s = _txt(df, c)
        for l in levels: X[f'{c}={l}'] = np.where(s.isna(), np.nan, (s == l).astype(float))
    cls = _txt(df,'dzclass').fillna(_txt(df,'dzgroup').map(CLASS_OF))
    for l in ['ARF/MOSF','COPD/CHF/Cirrhosis','Cancer','Coma']:
        X[f'class={l}'] = np.where(cls.isna(), np.nan, (cls == l).astype(float))
    d, day = _txt(df,'dnr'), _num(df,'dnrday')
    e = pd.Series(np.nan, index=df.index)
    e[d == 'no dnr'] = 0.
    e[d == 'dnr before sadm'] = 1.
    m = (d == 'dnr after sadm') & day.notna()
    e[m] = (day[m] <= 3).astype(float)
    X['dnr_by_day3'] = e
    return X

# ---------------------------------------------------------------- the model
import lightgbm as lgb, xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, SplineTransformer, StandardScaler

def log1p_pos(a): return np.log1p(np.clip(a, 0, None))
def logit(p): p = np.clip(p, 1e-4, 1-1e-4); return np.log(p/(1-p))
def expit(z): return 1/(1+np.exp(-z))

def blanked(df, rng, hi=.5):
    """Copy of the spreadsheet with random cells emptied, a different share for each patient."""
    share = rng.uniform(0, hi, (len(df), 1))
    return df.mask(pd.DataFrame(rng.random(df.shape) < share, index=df.index, columns=df.columns))

def make_lr(cols):
    lo = LOG; num = [c for c in KNOTS if c not in LOG]; rest = [c for c in cols if c not in num+lo]
    sp = lambda: SplineTransformer(n_knots=5, degree=3, knots='quantile', extrapolation='constant')
    return make_pipeline(ColumnTransformer([
        ('n', make_pipeline(SimpleImputer(strategy='median'), sp()), num),
        ('l', make_pipeline(SimpleImputer(strategy='median'), FunctionTransformer(log1p_pos), sp()), lo),
        ('r', make_pipeline(SimpleImputer(strategy='most_frequent'), StandardScaler()), rest),
        ('m', MissingIndicator(features='all'), list(cols))]),
        StandardScaler(), LogisticRegression(C=.003, max_iter=2000))

class Blend:
    """Average of four models, each trained on the real rows plus copies with cells blanked out."""
    def fit(self, df, seed=0, copies=2):
        rng = np.random.default_rng(seed); n = len(df)
        y = (df['d.time'] >= 182).astype(int).values
        t = df['d.time'].values.astype(float); t = np.where(df['death'].values == 1, t, -t)
        X = pd.concat([features(df)] + [features(blanked(df, rng)) for _ in range(copies)], ignore_index=True)
        k = copies+1; Y = np.tile(y, k); T = np.tile(t, k); w = np.r_[np.ones(n), np.full(n*copies, .6)]
        self.cols = list(X)
        self.lr = make_lr(self.cols).fit(X, Y, logisticregression__sample_weight=w)
        self.lgb = [lgb.LGBMClassifier(n_estimators=450, learning_rate=.025, num_leaves=8, min_child_samples=50, subsample=.7,
            subsample_freq=1, colsample_bytree=.4, reg_lambda=5, verbose=-1, n_jobs=1, random_state=s).fit(X, Y, sample_weight=w) for s in range(3)]
        self.xgb = [xgb.XGBClassifier(n_estimators=450, learning_rate=.025, max_depth=4, min_child_weight=12, subsample=.7,
            colsample_bytree=.35, reg_lambda=5, n_jobs=1, random_state=s).fit(X, Y, sample_weight=w) for s in range(3)]
        dm = xgb.DMatrix(X, T, weight=w)
        self.cox = [xgb.train(dict(objective='survival:cox', eta=.025, max_depth=4, min_child_weight=12, subsample=.7,
            colsample_bytree=.35, reg_lambda=5, nthread=1, seed=s), dm, 400) for s in range(2)]
        self.coxcal = LogisticRegression().fit(self._cox(X), Y, sample_weight=w)
        return self
    def _cox(self, X):
        dm = xgb.DMatrix(X); return np.mean([m.predict(dm, output_margin=True) for m in self.cox], 0).reshape(-1, 1)
    def predict(self, df):
        X = features(df)[self.cols]
        z = [logit(self.lr.predict_proba(X)[:, 1]),
             np.mean([logit(m.predict_proba(X)[:, 1]) for m in self.lgb], 0),
             np.mean([logit(m.predict_proba(X)[:, 1]) for m in self.xgb], 0),
             logit(self.coxcal.predict_proba(self._cox(X))[:, 1])]
        return expit(np.mean(z, 0))
