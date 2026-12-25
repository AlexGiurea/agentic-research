import os; os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'
import json, joblib, numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss, log_loss
from common import prepare

d = pd.read_csv('patients.csv')
arr = pd.to_datetime(d.arrival_date)
dd = (pd.to_datetime(d.death_date) - arr).dt.days
fu = (pd.to_datetime(d.last_news_date) - arr).dt.days
assert ((dd <= 182) | (fu >= 182) | (dd > 182)).all()   # every outcome is known
y = (~(dd <= 182)).astype(int).values
X = prepare(d)

def models():
    return {
     'logistic': make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)),
     'lightgbm': lgb.LGBMClassifier(n_estimators=300, learning_rate=0.015, num_leaves=11, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5, n_jobs=1, verbose=-1, random_state=1),
     'xgboost': xgb.XGBClassifier(n_estimators=350, learning_rate=0.015, max_depth=3, min_child_weight=10, subsample=0.8, colsample_bytree=0.7, reg_lambda=5, n_jobs=1, random_state=1),
     'forest': make_pipeline(SimpleImputer(strategy='median'), RandomForestClassifier(n_estimators=300, min_samples_leaf=15, max_features=0.25, n_jobs=1, random_state=1))}

def fit_predict(tr, te):
    p = {}
    for k, m in models().items():
        m.fit(X.iloc[tr], y[tr]); p[k] = m.predict_proba(X.iloc[te])[:,1]
    p['blend'] = (p['logistic'] + p['lightgbm'] + p['xgboost']) / 3
    return p

def score(t, p):
    return dict(auc=roc_auc_score(t,p), acc=accuracy_score(t,p>=.5), brier=brier_score_loss(t,p), logloss=log_loss(t,p))

res = {}; oof = {}
for seed in (0,1):
    pr = {}
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        for k, v in fit_predict(tr, te).items():
            pr.setdefault(k, np.zeros(len(y)))[te] = v
    for k in pr: res.setdefault(k, []).append(score(y, pr[k]))
    if seed == 0: oof = pr
print('CROSS VALIDATION')
for k, v in res.items(): print(k, pd.DataFrame(v).mean().round(4).to_dict())

tr = np.where(arr < '2023-01-01')[0]; te = np.where(arr >= '2023-01-01')[0]
pt = fit_predict(tr, te)
print('LATER PATIENTS (train 2021-22, test 2023+)', len(tr), len(te))
for k, v in pt.items(): print(k, {a: round(b,4) for a,b in score(y[te], v).items()})

p = oof['blend']
print('share alive', y.mean())
print('calibration'); print(pd.DataFrame({'p':p,'y':y}).groupby(pd.cut(p, np.arange(0,1.01,.1))).agg(predicted=('p','mean'), actual=('y','mean'), n=('y','size')).round(3))
print('subgroups')
for c, g in [('problem', d.main_problem), ('age', pd.cut(d.age,[0,60,70,80,200])), ('sex', d.sex), ('lives', d.lives.fillna('unknown'))]:
    for lv in sorted(g.unique()):
        m = (g == lv).values
        print(c, lv, m.sum(), 'auc %.3f acc %.3f pred %.3f actual %.3f' % (roc_auc_score(y[m],p[m]), accuracy_score(y[m],p[m]>=.5), p[m].mean(), y[m].mean()))
sure = (p>=.8)|(p<=.2); print('sure share', sure.mean(), 'sure acc', accuracy_score(y[sure], p[sure]>=.5), 'middle share', ((p>.35)&(p<.65)).mean())

final = models(); del final['forest']
for m in final.values(): m.fit(X, y)
joblib.dump({'models': final, 'columns': list(X.columns)}, 'model.joblib', compress=3)

# what matters: shuffle one group of facts at a time on patients the model did not see
groups = {'Age':['age'], 'Main illness':[c for c in X if c.startswith('main_problem=')],
 'Kidney function':['egfr_d3'], 'Blood protein (albumin)':['albumin_d3'], 'Lactate':['lactate_d3'],
 'Breathing and oxygen':['breaths_d1','breaths_d3','oxygen_level'], 'Heart rate and blood pressure':['pulse_d1','pulse_d3','upper_pressure_d3'],
 'Confusion':[c for c in X if c.startswith('confused')], 'Everyday independence before (walking, home)':[c for c in X if c.startswith(('walks','lives'))],
 'Health history (illnesses, medicines, earlier stays, falls)':['long_term_conditions','home_medicines','earlier_stay_days','falls_last_year'],
 'Infection signs (fever, CRP)':['fever_days_d1_d3','crp_d3'], 'Other blood tests (haemoglobin, troponin)':['haemoglobin_d3','troponin_d1'],
 'Weight and nutrition':['weight_kg','nutrition_score'], 'Sex':[c for c in X if c.startswith('sex=')], 'How they arrived':[c for c in X if c.startswith('arrival=')]}
rng = np.random.default_rng(0); drop = {k:[] for k in groups}
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
    ms = models(); del ms['forest']
    for m in ms.values(): m.fit(X.iloc[tr], y[tr])
    pred = lambda Z: np.mean([m.predict_proba(Z)[:,1] for m in ms.values()], axis=0)
    base = roc_auc_score(y[te], pred(X.iloc[te]))
    for k, cols in groups.items():
        for _ in range(3):
            Z = X.iloc[te].copy(); Z[cols] = Z[cols].values[rng.permutation(len(Z))]
            drop[k].append(base - roc_auc_score(y[te], pred(Z)))
print('IMPORTANCE'); print(pd.Series({k: np.mean(v) for k,v in drop.items()}).sort_values(ascending=False).round(4))
for name, col, bins in [('age','age',[0,50,60,70,80,90,200]),('egfr','egfr_d3',[0,30,45,60,90,200]),('alb','albumin_d3',[0,25,30,35,99]),('lac','lactate_d3',[0,2,3,4,99])]:
    print(name, pd.Series(y).groupby(pd.cut(d[col],bins)).agg(['mean','count']).round(3).to_dict('index'))
