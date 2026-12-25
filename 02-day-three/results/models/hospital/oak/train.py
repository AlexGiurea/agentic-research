import pandas as pd, numpy as np, joblib, lightgbm as lgb, xgboost as xgb
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, SplineTransformer, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score as auc, accuracy_score as acc, log_loss, brier_score_loss as br
from features import make
d=pd.read_csv('patients.csv')
dd=(pd.to_datetime(d.death_date)-pd.to_datetime(d.arrival_date)).dt.days
y=(~(dd<=182)).astype(int).values
X=make(d)
imp=lambda:SimpleImputer(strategy='median',add_indicator=True)
def models():
    return {
 'logit':make_pipeline(imp(),StandardScaler(),LogisticRegression(C=0.1,max_iter=5000)),
 'spline':make_pipeline(imp(),SplineTransformer(n_knots=5,degree=3),LogisticRegression(C=0.03,max_iter=5000)),
 'lgb':lgb.LGBMClassifier(n_estimators=400,learning_rate=0.015,num_leaves=15,min_child_samples=40,subsample=0.8,subsample_freq=1,colsample_bytree=0.7,reg_lambda=5,n_jobs=1,verbose=-1),
 'xgb':xgb.XGBClassifier(n_estimators=500,learning_rate=0.015,max_depth=3,subsample=0.8,colsample_bytree=0.7,reg_lambda=5,n_jobs=1),
 'et':make_pipeline(imp(),ExtraTreesClassifier(n_estimators=300,min_samples_leaf=5,max_features=0.5,n_jobs=1,random_state=0)),
 'svc':make_pipeline(imp(),StandardScaler(),SVC(C=0.5,gamma=0.01,probability=True,random_state=0)),
    }
def rep(n,t,p): print(f'{n:8s} auc {auc(t,p):.4f} acc {acc(t,p>0.5):.4f} ll {log_loss(t,p):.4f} brier {br(t,p):.4f}')

import warnings; warnings.filterwarnings('ignore')
use=['logit','spline','lgb']
def fit(Xa,ya):
    m=models(); m['lgb']=make_pipeline(imp(),m['lgb'])
    return [m[k].fit(Xa,ya) for k in use]
def pred(ms,Xa): return np.mean([m.predict_proba(Xa)[:,1] for m in ms],0)
groups={'Age':['age'],'Main illness':['main_problem'],'Other long-term illnesses':['long_term_conditions'],
'Walking and living situation before the stay':['walks_unaided','lives'],'Confusion on day 3':['confused_d3'],'Oxygen on day 3':['oxygen_d3'],
'Blood tests on day 3 (and troponin day 1)':['lactate_d3','egfr_d3','albumin_d3','haemoglobin_d3','crp_d3','troponin_d1'],
'Pulse, breathing, blood pressure, fever':['pulse_d1','pulse_d3','breaths_d1','breaths_d3','upper_pressure_d3','fever_days_d1_d3'],
'Palliative care team / feeding tube':['palliative_team','feeding_tube'],'Earlier hospital days, falls, medicines':['earlier_stay_days','falls_last_year','home_medicines'],
'Weight and dietitian score':['weight_kg','nutrition_score'],'Sex and how they arrived':['sex','arrival']}
oof=np.zeros(len(y)); drop={g:[] for g in groups}; rng=np.random.default_rng(0); single={}
for tr,te in StratifiedKFold(5,shuffle=True,random_state=1).split(X,y):
    ms=fit(X.iloc[tr],y[tr]); oof[te]=pred(ms,X.iloc[te]); base=auc(y[te],oof[te]); raw=d.iloc[te]
    for g,cols in groups.items():
        v=[]
        for r in range(3):
            z=raw.copy(); z[cols]=raw[cols].values[rng.permutation(len(te))]
            v.append(base-auc(y[te],pred(ms,make(z))))
        drop[g].append(np.mean(v))
rep('final',y,oof)
print({g:round(float(np.mean(v)),4) for g,v in sorted(drop.items(),key=lambda a:-np.mean(a[1]))})
b=pd.cut(oof,[0,.2,.4,.6,.8,1]); print(pd.DataFrame({'b':b,'y':y,'p':oof}).groupby('b')[['p','y']].agg(['mean','count']))
print('sure',((oof<.2)|(oof>.8)).mean())
for c in ['main_problem','sex']:
    for v in d[c].unique():
        m=(d[c]==v).values; print(v,m.sum(),round(auc(y[m],oof[m]),3),round(acc(y[m],oof[m]>.5),3),round(y[m].mean(),2))
for name,col in [('age',pd.cut(d.age,[0,60,70,80,90,200])),('cond',d.long_term_conditions.clip(0,5)),('alb',pd.cut(d.albumin_d3,[0,25,30,35,100]))]:
    print(pd.Series(y).groupby(col).agg(['mean','count']))
tr=(d.arrival_date<'2023-04-01').values; rep('later',y[~tr],pred(fit(X[tr],y[tr]),X[~tr]))
joblib.dump(fit(X,y),'model.joblib',compress=3)
