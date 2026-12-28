"""Fit the model on patients.csv and save it to model.joblib.  `python3 train.py check` also re-tests it."""
import os, sys
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v] = '1'
import numpy as np, pandas as pd, joblib, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb, xgboost as xgb
from features import make_X, CATS

H = [14, 60, 182, 365, 730]
XGB = dict(learning_rate=0.01, max_depth=4, min_child_weight=15, subsample=0.8, colsample_bytree=0.6, reg_lambda=3, n_jobs=1)

def with_gaps(X, t, died, copies=3):
    """Training data = 3 copies of the real rows + 1 copy with random cells blanked, so the model
    learns to cope with half-filled-in patients instead of assuming the worst."""
    rng = np.random.default_rng(3)
    A = X.copy()
    rate = rng.random((len(A), 1))                      # each row loses a different share of cells
    plain = [c for c in A if '=' not in c]
    V = A[plain].values.copy(); V[rng.random(V.shape) < rate] = np.nan; A[plain] = V
    for g in CATS:
        cols = [c for c in A if c.startswith(g + '=')]
        A.loc[rng.random(len(A)) < rate[:, 0], cols] = 0.0
    return pd.concat([X]*copies + [A]), np.tile(t, copies+1), np.tile(died, copies+1)

class Median:
    """Fill gaps with the median; add a was-it-missing flag only where gaps are common (>2%)."""
    def __init__(self, X):
        self.med = X.median(); self.flag = [c for c in X if X[c].isna().mean() > 0.05]
    def __call__(self, X):
        return np.hstack([X.fillna(self.med).values, X[self.flag].isna().values.astype(float)])

def fit(X, t, died):
    fill = Median(X)                                    # learned from the real rows only
    X, t, died = with_gaps(X, t, died)
    y = (t > 182).astype(int)
    scale = StandardScaler().fit(fill(X))
    m = {
      'fill': fill, 'scale': scale,
      'logit': LogisticRegression(C=0.03, max_iter=5000).fit(scale.transform(fill(X)), y),
      'rf': RandomForestClassifier(400, min_samples_leaf=20, max_features=0.2, n_jobs=1, random_state=0).fit(fill(X), y),
      'lgb': lgb.LGBMClassifier(n_estimators=500, learning_rate=0.01, num_leaves=15, min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=4, n_jobs=1, verbose=-1).fit(X, y),
      'xgb': xgb.XGBClassifier(n_estimators=600, **XGB).fit(X, y),
    }
    # One model that learns "still alive after h days?" for several h; we ask it about h=182.
    Xl = pd.concat([X.assign(h=np.log(h)) for h in H])
    yl = np.concatenate([(t > h) | (died == 0) for h in H]).astype(int)
    m['multi'] = xgb.XGBClassifier(n_estimators=900, **XGB).fit(Xl, yl)
    return m

def predict(m, X):
    F = m['fill'](X)
    p = [m['logit'].predict_proba(m['scale'].transform(F))[:, 1], m['rf'].predict_proba(F)[:, 1]]
    p += [m[k].predict_proba(X)[:, 1] for k in ('lgb','xgb')]
    p.append(m['multi'].predict_proba(X.assign(h=np.log(182)))[:, 1])
    return np.mean(p, axis=0)

if __name__ == '__main__':
    d = pd.read_csv('patients.csv'); X = make_X(d)
    t, died = d['d.time'].values, d['death'].values
    y = (t > 182).astype(int)
    if 'check' in sys.argv:
        # fresh random splits, not the ones used to choose the method
        scores, oof_all, sparse = [], np.zeros(len(y)), np.zeros(len(y))
        keep = ['age','sex','dzgroup','dzclass','ca','num.co']
        groups = {'illness type':[c for c in X if c.startswith(('dzgroup','dzclass'))], 'cancer':[c for c in X if c.startswith('ca=')],
                  'age':['age'], 'coma score':['scoma'], 'overall sickness score (aps)':['aps'], 'daily-activity scores':['adlp','adls','adlsc'],
                  'days in hospital before study':['hday'], 'blood tests':['alb','bili','crea','sod','ph','glucose','bun','wblc','pafi'],
                  'vital signs':['meanbp','hrt','resp','temp'], 'urine output':['urine'], 'number of other illnesses':['num.co'],
                  'sex, race, income, schooling':[c for c in X if c.startswith(('sex','race'))]+['income','edu']}
        drop = {g: 0.0 for g in groups}
        rng = np.random.default_rng(0)
        for r in (101, 102):
            oof = np.zeros(len(y))
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, y):
                m = fit(X.iloc[tr], t[tr], died[tr]); Xte = X.iloc[te]
                oof[te] = predict(m, Xte)
                base = roc_auc_score(y[te], oof[te])
                for g, cols in groups.items():
                    Z = Xte.copy(); Z[cols] = Z[cols].values[rng.permutation(len(Z))]
                    drop[g] += (base - roc_auc_score(y[te], predict(m, Z))) / 10
                Z = make_X(d.iloc[te][keep]); sparse[te] = predict(m, Z)
            scores.append((roc_auc_score(y, oof), accuracy_score(y, oof >= 0.5), brier_score_loss(y, oof)))
            oof_all += oof / 2
        p = oof_all
        print('auc/acc/brier per repeat', np.round(scores, 4).tolist())
        print('always guess majority acc', max(y.mean(), 1-y.mean()))
        print('only age/sex/illness/cancer: auc', roc_auc_score(y, sparse), 'acc', accuracy_score(y, sparse >= 0.5), 'mean pred', sparse.mean(), 'true', y.mean())
        band = pd.cut(p, [0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1])
        print(pd.DataFrame({'p':p,'y':y}).groupby(band).agg(predicted=('p','mean'), actual=('y','mean'), n=('y','size')))
        for g, idx in d.groupby('dzgroup').indices.items():
            print(g, len(idx), 'alive', round(float(y[idx].mean()),2), 'auc', round(roc_auc_score(y[idx], p[idx]),3), 'acc', round(accuracy_score(y[idx], p[idx] >= .5),3))
        for c in ('race','sex'):
            for g, idx in d.groupby(c).indices.items():
                print(g, len(idx), 'alive', round(float(y[idx].mean()),2), 'pred', round(float(p[idx].mean()),2), 'auc', round(roc_auc_score(y[idx], p[idx]),3))
        conf = (p >= .8) | (p <= .2); print('confident share', conf.mean(), 'acc there', accuracy_score(y[conf], p[conf] >= .5))
        print('AUC lost when shuffled', {g: round(v, 4) for g, v in sorted(drop.items(), key=lambda kv: -kv[1])})
    import train                                        # so the saved object is 'train.Median'
    joblib.dump(train.fit(X, t, died), 'model.joblib', compress=3)
