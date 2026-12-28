import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, joblib, json
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
import lightgbm as lgb, xgboost as xgb
from model import features

d = pd.read_csv('patients.csv')
days = (pd.to_datetime(d.death_date) - pd.to_datetime(d.arrival_date)).dt.days
follow = (pd.to_datetime(d.last_news_date) - pd.to_datetime(d.arrival_date)).dt.days
assert not (d.death_date.isna() & (follow < 182)).any()
y = (~(days <= 182)).astype(int).values

def pipe(*s): return make_pipeline(SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True), *s)
M = {
 'logistic': lambda: pipe(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)),
 'spline': lambda: pipe(SplineTransformer(n_knots=5, degree=3), StandardScaler(), LogisticRegression(C=0.01, max_iter=5000)),
 'lightgbm': lambda: pipe(lgb.LGBMClassifier(n_estimators=300, learning_rate=0.015, num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5, n_jobs=1, verbose=-1)),
 'xgboost': lambda: pipe(xgb.XGBClassifier(n_estimators=400, learning_rate=0.015, max_depth=3, subsample=0.8, colsample_bytree=0.7, reg_lambda=5, n_jobs=1)),
}
def report(name, t, p):
    print(f'{name:34s} auc {roc_auc_score(t,p):.4f} acc {accuracy_score(t,p>=.5):.4f} brier {brier_score_loss(t,p):.4f}')
def fit(X, y): return [m().fit(X, y) for m in M.values()]
def pred(ms, X): return np.mean([m.predict_proba(X)[:,1] for m in ms], axis=0)

rng = np.random.default_rng(0)
hole = d.copy()
for c in d.columns:
    if c != 'patient': hole.loc[rng.random(len(d)) < 0.2, c] = np.nan
res = {}
for early in (True, False):
    X = features(d, early); Xh = features(hole, early)
    P = np.zeros(len(y)); H = np.zeros(len(y))
    for s in (0,1,2):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
            ms = fit(X.iloc[tr], y[tr]); P[te] += pred(ms, X.iloc[te])/3; H[te] += pred(ms, Xh.iloc[te])/3
    res[early] = P
    report(f'cv early={early}', y, P); report(f'cv early={early} 20% cells blank', y, H)
    order = np.argsort(pd.to_datetime(d.arrival_date).values, kind='stable'); cut = int(len(d)*.75)
    report(f'later period early={early}', y[order[cut:]], pred(fit(X.iloc[order[:cut]], y[order[:cut]]), X.iloc[order[cut:]]))

p = res[True]
print('calibration'); print(pd.DataFrame({'p':p,'y':y}).groupby(pd.cut(p, np.arange(0,1.01,.1)), observed=True).agg(['mean','size']).to_string())
for name, g in [('sex', d.sex), ('problem', d.main_problem), ('age', pd.cut(d.age,[0,60,70,80,120]))]:
    for k in g.dropna().unique():
        m = (g == k).values; report(f'{name} {k} n={m.sum()} alive={y[m].mean():.2f}', y[m], p[m])
for lo, hi in [(0,.2),(.2,.8),(.8,1.01)]:
    m=(p>=lo)&(p<hi); print('band',lo,hi,m.mean().round(3),y[m].mean().round(3), ((p[m]>=.5)==y[m]).mean().round(3))

# what an (unusable) model that peeks at whole-stay columns would score, for the report
X = features(d).copy()
for c in ['lactate_peak','antibiotic_days','nurse_hours','mobility_score','ward_moves','bill_eur']: X[c]=d[c]
for v in ['home','rehab','care home','died']: X['left_'+v]=(d.left_to==v).astype(float)
P=np.zeros(len(y))
for tr,te in StratifiedKFold(5,shuffle=True,random_state=0).split(X,y): P[te]=pred(fit(X.iloc[tr],y[tr]),X.iloc[te])
report('WITH later-known columns (cheating)', y, P)

joblib.dump({'early': fit(features(d, True), y), 'basic': fit(features(d, False), y)}, 'model.joblib', compress=3)
