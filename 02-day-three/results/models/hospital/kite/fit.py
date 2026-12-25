import numpy as np, pandas as pd, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score as auc
from model import features
d=pd.read_csv('patients.csv')
y=1-((pd.to_datetime(d.death_date)-pd.to_datetime(d.arrival_date)).dt.days<=182).astype(int)
X=features(d)
m=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),LogisticRegression(C=.1,max_iter=5000))
p=cross_val_predict(m,X,y,cv=StratifiedKFold(10,shuffle=True,random_state=7),method='predict_proba')[:,1]
print(auc(y,p),((p>.5)==y).mean(),y.mean())
b=pd.cut(p,[0,.1,.3,.5,.7,.9,1]); print(pd.DataFrame({'p':p,'y':y,'b':b}).groupby('b').agg(n=('y','size'),pred=('p','mean'),obs=('y','mean')))
h=p>.5; print('alive right when says alive',y[h].mean(),'died right when says died',1-y[~h].mean(),'died caught',(~h[y==0]).mean(),'alive caught',h[y==1].mean())
for g,i in d.groupby('main_problem').indices.items(): print(g,len(i),round(auc(y.iloc[i],p[i]),3),round(float(((p[i]>.5)==y.iloc[i]).mean()),3))
print('age only',auc(y,-d.age))
# random empty cells
rng=np.random.default_rng(0)
m.fit(X,y)
for f in [.1,.3]:
    e=d.mask(pd.DataFrame(rng.random(d.shape)<f,columns=d.columns))
    q=m.predict_proba(features(e))[:,1]; print('blank',f,auc(y,q),((q>.5)==y).mean())
joblib.dump(m,'model.joblib')
