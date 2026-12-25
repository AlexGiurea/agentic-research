import os, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from features import build, target
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score as auc, accuracy_score as acc, log_loss, brier_score_loss
import lightgbm as lgb, xgboost as xgb
d=pd.read_csv('patients.csv'); X=build(d); y=target(d).values.astype(int)
def imp(): return SimpleImputer(strategy='median',add_indicator=True)
M={'logit':make_pipeline(imp(),StandardScaler(),LogisticRegression(C=0.1,max_iter=5000)),
'spline_logit':make_pipeline(imp(),SplineTransformer(n_knots=5,degree=3),StandardScaler(),LogisticRegression(C=0.01,max_iter=5000)),
'lgb':lgb.LGBMClassifier(n_estimators=400,learning_rate=0.015,num_leaves=15,min_child_samples=40,subsample=0.8,subsample_freq=1,colsample_bytree=0.7,reg_lambda=3,n_jobs=1,verbose=-1),
'xgb':xgb.XGBClassifier(n_estimators=500,learning_rate=0.015,max_depth=3,min_child_weight=10,subsample=0.8,colsample_bytree=0.7,reg_lambda=3,n_jobs=1),
'hgb':HistGradientBoostingClassifier(max_iter=300,learning_rate=0.02,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=2),
'extra':make_pipeline(imp(),ExtraTreesClassifier(n_estimators=400,min_samples_leaf=5,max_features=0.4,n_jobs=1,random_state=0)),
'mlp':make_pipeline(imp(),StandardScaler(),MLPClassifier((16,),alpha=2.0,max_iter=1500,random_state=0)),
'svm':make_pipeline(imp(),StandardScaler(),SVC(C=0.5,gamma=0.01,probability=True,random_state=0)),
}
def show(n,yy,p): print(f'{n:28s} auc {auc(yy,p):.4f} acc {acc(yy,p>=.5):.4f} ll {log_loss(yy,p):.4f} brier {brier_score_loss(yy,p):.4f}',flush=True)
P={k:np.zeros(len(y)) for k in M}
R=3
for r in range(R):
    for tr,te in StratifiedKFold(10,shuffle=True,random_state=r).split(X,y):
        for k,m in M.items():
            if k=='svm' and r>0: continue
            m.fit(X.iloc[tr],y[tr]); P[k][te]+=m.predict_proba(X.iloc[te])[:,1]/(1 if k=='svm' else R)
for k in M: show(k,y,P[k])
for c in [('logit','lgb'),('spline_logit','lgb'),('spline_logit','xgb'),('spline_logit','mlp'),('spline_logit','lgb','mlp'),('spline_logit','xgb','extra','mlp'),('spline_logit','lgb','mlp','svm')]:
    show('+'.join(c),y,np.mean([P[k] for k in c],0))
# train on earlier patients, test on later ones
date=pd.to_datetime(d.arrival_date); cut=date.quantile(0.75); tr=date<=cut; te=~tr
print('later-patient test',cut.date(),tr.sum(),te.sum())
Q={}
for k,m in M.items(): m.fit(X[tr],y[tr]); Q[k]=m.predict_proba(X[te])[:,1]; show(k,y[te],Q[k])
show('spline+lgb+mlp',y[te],(Q['spline_logit']+Q['lgb']+Q['mlp'])/3)
