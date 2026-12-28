"""Shared feature preparation. Every patient is processed on their own (no batch statistics)."""
import numpy as np, pandas as pd

NUM = ['age','num.co','scoma','aps','hday','diabetes','dementia','dnrday','meanbp','wblc','hrt','resp',
       'temp','pafi','alb','bili','crea','sod','ph','glucose','bun','urine','adlp','adls','adlsc']
CATS = {'sex':['female','male'],
        'dzgroup':['ARF/MOSF w/Sepsis','CHF','COPD','Cirrhosis','Colon Cancer','Coma','Lung Cancer','MOSF w/Malig'],
        'dzclass':['ARF/MOSF','COPD/CHF/Cirrhosis','Cancer','Coma'],
        'ca':['no','yes','metastatic'],
        'dnr':['no dnr','dnr before sadm','dnr after sadm']}
CLASS_OF = {'ARF/MOSF w/Sepsis':'ARF/MOSF','MOSF w/Malig':'ARF/MOSF','CHF':'COPD/CHF/Cirrhosis','COPD':'COPD/CHF/Cirrhosis',
            'Cirrhosis':'COPD/CHF/Cirrhosis','Colon Cancer':'Cancer','Lung Cancer':'Cancer','Coma':'Coma'}
LOG = ['num.co','hday','wblc','bili','crea','glucose','bun','urine','scoma','pafi']
MISS = ['pafi','ph','alb','bili','glucose','bun','urine','adlp','adls','crea']

def clean(df):
    """Read columns safely; tolerates empty cells, odd text and absent columns."""
    out = {}
    for c in NUM:
        s = pd.to_numeric(df[c], errors='coerce') if c in df else pd.Series(np.nan, index=df.index)
        out[c] = s.astype(float).replace([np.inf,-np.inf], np.nan)
    for c, lv in CATS.items():
        s = df[c].astype('string').str.strip() if c in df else pd.Series(pd.NA, index=df.index, dtype='string')
        look = {v.lower(): v for v in lv}
        out[c] = s.str.lower().map(look).astype(object)
    X = pd.DataFrame(out, index=df.index)
    for c in ['meanbp','hrt','resp']:          # zero = not recorded / arrest; flagged and blanked
        X[c+'_zero'] = (X[c] == 0).astype(float)
        X[c] = X[c].mask(X[c] == 0)
    X['alb'] = X['alb'].mask(X['alb'] > 8)
    X['dzclass'] = X['dzclass'].where(X['dzclass'].notna(), X['dzgroup'].map(CLASS_OF))
    X['adlsc'] = X['adlsc'].where(X['adlsc'].notna(), X['adls']).where(lambda s: s.notna(), X['adlp'])
    return X

def tree_features(df):
    X = clean(df)
    F = X[NUM+['meanbp_zero','hrt_zero','resp_zero']].copy()
    F['ca'] = X['ca'].map({'no':0,'yes':1,'metastatic':2}).astype(float)
    F['dnr'] = X['dnr'].map({'no dnr':0,'dnr before sadm':1,'dnr after sadm':2}).astype(float)
    F['male'] = X['sex'].map({'female':0,'male':1}).astype(float)
    for g in CATS['dzgroup']: F['g_'+g] = (X['dzgroup']==g).astype(float)
    for g in CATS['dzclass']: F['c_'+g] = (X['dzclass']==g).astype(float)
    F['bun_crea'] = X['bun']/X['crea'].clip(lower=.1)
    F['shock'] = X['hrt']/X['meanbp']
    F.columns = [''.join(ch if ch.isalnum() else '_' for ch in c) for c in F.columns]
    return F

class LinearFeatures:
    """Imputation, spline curves and disease interactions for the logistic model; fitted on training data only."""
    def fit(self, df):
        N = self._num(clean(df)); self.med = N.median().fillna(0); Z = N.fillna(self.med)
        self.knots = {c: np.unique(np.quantile(Z[c],[.05,.35,.65,.95])) for c in Z if Z[c].nunique()>8}
        M = self._raw(df); self.mu = M.mean(); self.sd = M.std().replace(0,1).clip(lower=.05); return self
    def _num(self, X):
        N = X[NUM].drop(columns=['dnrday','diabetes','dementia']).copy()
        for c in LOG: N[c] = np.log1p(N[c].clip(lower=0))
        return N
    def _raw(self, df):
        X = clean(df); N0 = self._num(X); N = N0.fillna(self.med); d = {}
        for c in N:
            x = N[c].values; d[c] = x
            k = self.knots.get(c)
            if k is not None and len(k) >= 3:   # restricted cubic spline
                p = lambda t: np.clip(x-t,0,None)**3
                for j in range(len(k)-2):
                    d[f'{c}_s{j}'] = (p(k[j]) - p(k[-2])*(k[-1]-k[j])/(k[-1]-k[-2]) + p(k[-1])*(k[-2]-k[j])/(k[-1]-k[-2]))/(k[-1]-k[0])**2
        for c in MISS: d['m_'+c] = (X[c].isna()).astype(float).values
        for c in ['diabetes','dementia']: d[c] = X[c].fillna(0).values
        for c in ['meanbp_zero','hrt_zero','resp_zero']: d[c] = X[c].values
        for c in ['dzgroup','ca','dnr','sex']:
            for v in CATS[c]: d[f'{c}={v}'] = (X[c]==v).astype(float).values
        d['dnr_day'] = np.where(X['dnr'].isin(['dnr before sadm','dnr after sadm']), X['dnrday'].fillna(1).clip(-1,3), 0)
        for g in CATS['dzclass']:
            f = (X['dzclass']==g).astype(float).values
            for c in ['age','aps','scoma','adlsc']: d[f'{c}*{g}'] = f*(N[c].values-self.med[c])
        return pd.DataFrame(d, index=df.index)
    def transform(self, df):
        return ((self._raw(df)-self.mu)/self.sd).clip(-6,6)

class Blend:
    """Average of four different models (logistic regression, two boosted-tree models, extra-trees)."""
    def __init__(self, seeds=(1,), blank_copies=0): self.seeds, self.blank_copies = seeds, blank_copies
    def fit(self, df, y):
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import ExtraTreesClassifier
        import lightgbm as lgb, xgboost as xgb
        df = df.reset_index(drop=True); y = np.asarray(y); w = np.ones(len(df))
        if self.blank_copies:                     # extra copies with random blanks: teaches the model to cope with gaps
            rng = np.random.default_rng(0); parts=[df]
            for _ in range(self.blank_copies):
                p = rng.uniform(0,.4,(len(df),1)); parts.append(df.astype(object).mask(rng.random(df.shape) < p))
            df = pd.concat(parts, ignore_index=True); y = np.tile(y, len(parts))
            w = np.r_[w, np.full(len(w)*self.blank_copies, .5/self.blank_copies)]
        self.lf = LinearFeatures().fit(df); T = tree_features(df); self.med = T.median().fillna(0); self.models = []
        self.models.append([('L', LogisticRegression(alpha=100, max_iter=3000).fit(self.lf.transform(df), y, sample_weight=w))])
        mcs = 40*(1+self.blank_copies)
        self.models.append([('T', lgb.LGBMClassifier(n_estimators=300, learning_rate=.02, num_leaves=8, min_child_samples=mcs, subsample=.7,
            subsample_freq=1, colsample_bytree=.3, reg_lambda=10, n_jobs=1, verbose=-1, random_state=s).fit(T, y, sample_weight=w)) for s in self.seeds])
        self.models.append([('T', xgb.XGBClassifier(n_estimators=500, learning_rate=.03, max_depth=2, min_child_weight=10, subsample=.7,
            colsample_bytree=.3, reg_lambda=10, n_jobs=1, random_state=s).fit(T, y, sample_weight=w)) for s in self.seeds])
        self.models.append([('I', ExtraTreesClassifier(300, min_samples_leaf=5*(1+self.blank_copies), max_features=.3, n_jobs=1, random_state=1)
            .fit(T.fillna(self.med), y, sample_weight=w))])
        return self
    def predict(self, df):
        T = tree_features(df); S = {'L': self.lf.transform(df), 'T': T, 'I': T.fillna(self.med)}
        return np.mean([np.mean([m.predict_proba(S[k])[:,1] for k, m in g], axis=0) for g in self.models], axis=0)
