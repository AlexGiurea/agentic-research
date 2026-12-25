"""Produces the accuracy figures quoted in report.md."""
import warnings; warnings.filterwarnings("ignore")
import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd
from model_core import *
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import *
d=pd.read_csv('patients.csv',dtype=str)
a=pd.to_datetime(d.arrival_date); y=(~((pd.to_datetime(d.death_date)-a).dt.days<=182)).astype(int).to_numpy()
Z=encode(d); rng=np.random.default_rng(0)
print('blank share',np.isnan(Z).mean(0).round(2))
sc=lambda y,p:[round(x,4) for x in(roc_auc_score(y,p),accuracy_score(y,p>=.5),log_loss(y,p),brier_score_loss(y,p))]
O={}
Cs=[.003,.01,.03,.1,1]; med={}
for rep in range(2):
  for tr,te in StratifiedKFold(5,shuffle=True,random_state=rep).split(Z,y):
    g=fit_gaussian(Z[tr]); A,B=fill(Z[tr],g),fill(Z[te],g)
    Zh=Z[te].copy(); Zh[rng.random(Zh.shape)<.15]=np.nan; H=fill(Zh,g)
    for C in Cs:
      m=LogisticRegression(C=C,max_iter=2000).fit(A,y[tr])
      O.setdefault(C,np.zeros((2,len(y))))[rep,te]=m.predict_proba(B)[:,1]
      if C==.03: med.setdefault('p',np.zeros((2,len(y))))[rep,te]=m.predict_proba(H)[:,1]
for C in Cs: print('C',C,np.mean([sc(y,O[C][r]) for r in(0,1)],0).round(4))
print('15% extra blanks',sc(y,med['p'][0]))
p=O[.03][0]
q=pd.cut(p,np.arange(0,1.01,.1)); print(pd.DataFrame({'p':p,'y':y}).groupby(q).agg({'p':'mean','y':['mean','size']}).round(3))
print('confusion',confusion_matrix(y,p>=.5))
b=[(lambda i:(roc_auc_score(y[i],p[i]),((p[i]>=.5)==y[i]).mean()))(rng.integers(0,len(y),len(y))) for _ in range(500)]; print('CI',np.percentile(b,[2.5,97.5],0).round(3))
age=d.age.astype(float)
for n,g in [('problem',d.main_problem),('sex',d.sex),('age',pd.cut(age,[0,60,70,80,120])),('lives',d.lives.fillna('blank')),('arrival',d.arrival)]:
  for k in sorted(g.unique(),key=str):
    i=(g==k).to_numpy(); print(n,k,i.sum(),sc(y[i],p[i])[:2],'pred',p[i].mean().round(3),'actual',y[i].mean().round(3))
tr=(a<'2023-01-01').to_numpy(); g=fit_gaussian(Z[tr]); m=LogisticRegression(C=.03,max_iter=2000).fit(fill(Z[tr],g),y[tr])
q=m.predict_proba(fill(Z[~tr],g))[:,1]; print('TEMPORAL train',tr.sum(),'test',(~tr).sum(),sc(y[~tr],q),'pred',q.mean(),'act',y[~tr].mean())
