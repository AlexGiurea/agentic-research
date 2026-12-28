"""Rebuilds model.json from patients.csv and prints the cross-checked results."""
import json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score as auc
from predict import design, standardise_and_fill, predict
d=pd.read_csv('patients.csv')
D=lambda c:pd.to_datetime(d[c])
a=D('arrival_date'); y=((D('last_news_date')-a).dt.days>182).astype(int).values
NUM=[c for c in d if d[c].dtype.kind in 'if' and c!='patient']
CAT={'sex':['F','M'],'arrival':['emergency','other hospital','planned'],
 'main_problem':['pneumonia','advanced cancer','heart failure','kidney failure','liver failure','major bleeding','sepsis','stroke'],
 'lives':['with others','alone','care home'],'walks_unaided':['yes','no'],'oxygen_d3':['none','nasal tube','mask','high flow'],
 'confused_d3':['no','yes'],'palliative_team':['no','yes'],'feeding_tube':['no','yes']}
def fit(d,y,num=NUM):
    spec=dict(num=num,cat=CAT,log=['crp_d3','troponin_d1','lactate_d3','earlier_stay_days'],range={c:[float(d[c].min()),float(d[c].max())] for c in num})
    X=design(d,spec); m=dict(spec=spec,mean=np.nanmean(X,0).tolist(),sd=np.nanstd(X,0).tolist())
    S=pd.DataFrame((X-m['mean'])/m['sd']).cov().values+.02*np.eye(X.shape[1]); m['cov']=S.tolist()
    c=LogisticRegression(C=.05,max_iter=1000).fit(standardise_and_fill(X,m),y)
    m['coef']=c.coef_[0].tolist(); m['intercept']=float(c.intercept_[0]); return m
if __name__=='__main__':
    rng=np.random.default_rng(0); R=[]; P=np.zeros(len(y)); Pn=np.zeros(len(y)); imp={}
    cols=NUM+list(CAT)
    for rep in range(5):
        p=np.zeros(len(y)); pn=p.copy()
        for tr,te in StratifiedKFold(5,shuffle=True,random_state=rep).split(d,y):
            m=fit(d.iloc[tr],y[tr]); T=d.iloc[te]; p[te]=predict(T,m)
            pn[te]=predict(T,fit(d.iloc[tr],y[tr],[c for c in NUM if c!='egfr_d3']))
            b=auc(y[te],p[te])
            for c in cols:
                Q=T.copy(); Q[c]=rng.permutation(Q[c].values); imp.setdefault(c,[]).append(b-auc(y[te],predict(Q,m)))
        R.append((auc(y,p),((p>=.5)==y).mean(),auc(y,pn),((pn>=.5)==y).mean())); P+=p/5
    print('AUC, acc | without eGFR',np.mean(R,0).round(4))
    B=[(lambda i:(auc(y[i],P[i]),((P[i]>=.5)==y[i]).mean()))(rng.integers(0,len(y),len(y))) for _ in range(500)]
    print('95% range',np.percentile(B,[2.5,97.5],axis=0).round(3))
    print(pd.DataFrame({'p':P,'y':y}).groupby(pd.cut(P,np.linspace(0,1,11))).agg(n=('y','size'),said=('p','mean'),real=('y','mean')).round(3))
    print('importance');print(pd.Series({k:np.mean(v) for k,v in imp.items()}).sort_values(ascending=False).round(4).to_string())
    for n,g in [('sex',d.sex),('age',pd.cut(d.age,[0,60,70,80,120])),('problem',d.main_problem)]:
        for k in sorted(g.unique()): i=(g==k).values; print(n,k,i.sum(),'auc %.3f acc %.3f said %.3f real %.3f'%(auc(y[i],P[i]),((P[i]>=.5)==y[i]).mean(),P[i].mean(),y[i].mean()))
    tr=(a<'2023-07-01').values; p=predict(d[~tr],fit(d[tr],y[tr])); print('later patients',(~tr).sum(),auc(y[~tr],p),((p>=.5)==y[~tr]).mean())
    m=fit(d,y); json.dump(m,open('model.json','w'))
    names=NUM+[c+'='+k for c in CAT for k in CAT[c][1:]]
    print('odds multiplier per unit (log columns: per log unit)');print((pd.Series(m['coef'],names)/m['sd']).round(3).to_string())
    print('last news after 2026-12-25:',(D('last_news_date')>'2026-12-25').sum())
    for c,b in [('age',[0,60,70,80,120]),('egfr_d3',[0,30,60,90,200]),('albumin_d3',[0,25,30,35,60]),('lactate_d3',[0,1,2,3,20]),('breaths_d3',[0,16,20,24,60]),('pulse_d3',[0,70,90,110,300])]:
        print(pd.Series(y).groupby(pd.cut(d[c],b,right=False)).agg(['size','mean']).round(2).T.to_string())
