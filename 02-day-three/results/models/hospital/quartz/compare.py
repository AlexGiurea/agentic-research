import numpy as np,pandas as pd,lightgbm as lgb,xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,SplineTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score,accuracy_score,brier_score_loss
from features import *
d=pd.read_csv('patients.csv');X=build(d);y=target(d).values
imp=lambda: SimpleImputer(strategy='median',add_indicator=True)
models={
 'logit':lambda:make_pipeline(imp(),StandardScaler(),LogisticRegression(C=0.3,max_iter=3000)),
 'spline':lambda:make_pipeline(imp(),SplineTransformer(n_knots=4,degree=3),LogisticRegression(C=0.05,max_iter=5000)),
 'lgb':lambda:lgb.LGBMClassifier(n_estimators=300,learning_rate=0.02,num_leaves=15,min_child_samples=50,subsample=0.8,subsample_freq=1,colsample_bytree=0.7,reg_lambda=5,n_jobs=1,verbose=-1),
 'xgb':lambda:xgb.XGBClassifier(n_estimators=400,learning_rate=0.02,max_depth=3,subsample=0.8,colsample_bytree=0.7,reg_lambda=5,n_jobs=1),
 'rf':lambda:make_pipeline(imp(),RandomForestClassifier(400,min_samples_leaf=10,max_features=0.2,n_jobs=1,random_state=0))}
P={k:np.zeros((3,len(y))) for k in models}
for r in range(3):
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=r).split(X,y):
        for k,m in models.items():
            P[k][r,te]=m().fit(X.iloc[tr],y[tr]).predict_proba(X.iloc[te])[:,1]
def rep(n,p): print(n,np.mean([roc_auc_score(y,q) for q in p]),np.mean([accuracy_score(y,q>.5) for q in p]),np.mean([brier_score_loss(y,q) for q in p]))
for k in P: rep(k,P[k])
for c in [['logit','lgb'],['spline','lgb'],['spline','lgb','xgb','rf'],['logit','spline','lgb','xgb']]:
    rep('+'.join(c),sum(P[k] for k in c)/len(c))
tr=(d.arrival_date<'2023-01-01').values
for k,m in models.items():
    P[k]=m().fit(X[tr],y[tr]).predict_proba(X[~tr])[:,1]
    print('time',k,roc_auc_score(y[~tr],P[k]),accuracy_score(y[~tr],P[k]>.5))
for name,drop in [('no pall/tube',['palliative_team','feeding_tube'])]:
    X2=X.drop(columns=drop);o=np.zeros(len(y))
    for a,b in StratifiedKFold(5,shuffle=True,random_state=0).split(X2,y):
        o[b]=models['spline']().fit(X2.iloc[a],y[a]).predict_proba(X2.iloc[b])[:,1]
    print(name,roc_auc_score(y,o),accuracy_score(y,o>.5))
