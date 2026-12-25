"""Rebuilds and tests the model: python3 train.py  -> model.json, results.json"""
import os; os.environ['OMP_NUM_THREADS']='1'
import json,numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score,accuracy_score,brier_score_loss,confusion_matrix
import predict as P
def em(X,it=30):
    X=X.to_numpy(float);u=np.isnan(X);mu=np.nanmean(X,0);S=np.diag(np.nanvar(X,0)+1e-9);n=len(X)
    pats,inv=np.unique(u,axis=0,return_inverse=True)
    for _ in range(it):
        E=np.where(u,0,X-mu);C=np.zeros_like(S)
        for j,q in enumerate(pats):
            if not q.any():continue
            r=np.where(inv==j)[0];k=~q;G=np.linalg.solve(S[np.ix_(k,k)],S[np.ix_(k,q)])
            E[np.ix_(r,q)]=E[np.ix_(r,k)]@G;C[np.ix_(q,q)]+=len(r)*(S[np.ix_(q,q)]-S[np.ix_(q,k)]@G)
        m=E.mean(0);S=(E.T@E-n*np.outer(m,m)+C)/n+1e-8*np.eye(len(S));mu=mu+m
    return mu,S,E-m
def fit(d,t,ev,l2=20):
    a=pd.to_datetime(d.arrival_date);cu={c:float(((pd.to_datetime(d[c+'_date'])-a).dt.days[d[c]=='yes']<=2).mean()) for c in P.CARE}
    X=P.features(d,cu);lo,hi=X.min(),X.max();mu,S,E=em(X)
    sd=np.sqrt(np.diag(S));A=np.c_[np.ones(len(E)),E/sd];L=np.log(np.maximum(t,1))
    def f(w):
        s=np.exp(w[-1]);z=(L-A@w[:-1])/s;lc=norm.logcdf(-z);h=np.exp(norm.logpdf(z)-lc)
        nll=-(np.where(ev,norm.logpdf(z)-w[-1],lc)).sum()+l2/2*(w[1:-1]**2).sum()
        gw=-(A.T@np.where(ev,z,h))/s;gw[1:]+=l2*w[1:-1]
        return nll,np.r_[gw,-(np.where(ev,z*z-1,z*h)).sum()]
    r=minimize(f,np.r_[L.mean(),np.zeros(E.shape[1]),.5],jac=True,method='L-BFGS-B',options=dict(maxiter=1000));w=r.x
    return dict(names=list(X),mean=mu.tolist(),cov=S.tolist(),coef=(w[1:-1]/sd).tolist(),intercept=float(w[0]),sigma=float(np.exp(w[-1])),low=lo.tolist(),high=hi.tolist(),care_undated=cu)
pred=lambda d,m:P.score(P.features(d,m['care_undated']),m)
if __name__=='__main__':
    d=pd.read_csv('patients.csv');a=pd.to_datetime(d.arrival_date);t=(pd.to_datetime(d.last_news_date)-a).dt.days.values;ev=d.death_date.notna().values;y=(t>182).astype(int)
    R={};M=lambda y,p:dict(n=len(y),auc=roc_auc_score(y,p),acc=accuracy_score(y,p>=.5),brier=brier_score_loss(y,p),mean_pred=float(p.mean()),alive=float(y.mean()))
    o=(a<'2023-07-01').values;m=fit(d[o],t[o],ev[o]);p=pred(d[~o],m);R['later_patients']=M(y[~o],p)
    b=np.random.default_rng(0);q=[]
    for _ in range(1000):
        i=b.integers(0,len(p),len(p));q.append((roc_auc_score(y[~o][i],p[i]),((p[i]>=.5)==y[~o][i]).mean()))
    R['later_ci']=np.percentile(q,[2.5,97.5],axis=0).T.tolist()
    p=np.zeros(len(d))
    for tr,te in RepeatedStratifiedKFold(n_splits=10,n_repeats=2,random_state=7).split(d,y):p[te]+=pred(d.iloc[te],fit(d.iloc[tr],t[tr],ev[tr]))/2
    R['cv']=M(y,p);R['confusion']=confusion_matrix(y,p>=.5).tolist()
    g=pd.cut(p,np.linspace(0,1,11));R['calibration']=[dict(band=str(k),n=int((g==k).sum()),pred=float(p[g==k].mean()),alive=float(y[g==k].mean())) for k in g.categories]
    ag=pd.cut(d.age,[0,60,70,80,120]).astype(str)
    R['groups']={f'{n}:{k}':M(y[(s==k).values],p[(s==k).values]) for n,s in (('problem',d.main_problem),('sex',d.sex),('age',ag),('arrival',d.arrival)) for k in sorted(s.unique())}
    m=fit(d,t,ev);json.dump(m,open('model.json','w'));json.dump(R,open('results.json','w'),indent=1)
    print(json.dumps(R,indent=None));sd=np.sqrt(np.diag(m['cov']));print(m['sigma'],m['care_undated']);print((pd.Series(m['coef'],m['names'])*sd).sort_values(key=abs,ascending=False).round(3))
