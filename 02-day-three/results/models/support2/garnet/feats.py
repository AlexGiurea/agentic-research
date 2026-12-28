"""Shared feature preparation. Uses only facts known by day 3 of the study stay."""
import numpy as np, pandas as pd
NUM=['age','num.co','scoma','aps','hday','diabetes','dementia','meanbp','wblc','hrt','resp','temp','pafi','alb','bili',
     'crea','sod','ph','glucose','bun','urine']
DZ=['ARF/MOSF w/Sepsis','CHF','COPD','Cirrhosis','Colon Cancer','Coma','Lung Cancer','MOSF w/Malig']
CA={'no':0,'yes':1,'metastatic':2}
def features(d):
    d=d.copy(); X=pd.DataFrame(index=d.index)
    for c in NUM: X[c]=pd.to_numeric(d[c],errors='coerce') if c in d else np.nan
    n=lambda c: pd.to_numeric(d[c],errors='coerce') if c in d else pd.Series(np.nan,index=d.index)
    # daily-living score: family's answer, else the patient's answer put on the same scale
    X['adl']=n('adls').fillna(0.495+0.6724*n('adlp'))
    def s(c): return d[c].astype('string').str.strip() if c in d else pd.Series(pd.NA,index=d.index,dtype='string')
    dz=s('dzgroup')
    for z in DZ: X['dz_'+z]=np.where(dz.isna(),np.nan,(dz==z).fillna(False).astype(float))
    X['ca']=s('ca').str.lower().map(CA).astype(float)
    X['male']=s('sex').str.lower().map({'male':1.,'female':0.}).astype(float)
    dnr=s('dnr').str.lower(); day=pd.to_numeric(d['dnrday'],errors='coerce') if 'dnrday' in d else pd.Series(np.nan,index=d.index)
    r=pd.Series(np.nan,index=d.index)
    r[(dnr=='no dnr').fillna(False)]=0.
    r[(dnr=='dnr before sadm').fillna(False)]=1.
    a=(dnr=='dnr after sadm').fillna(False)
    r[a&(day<=3)]=1.; r[a&(day>3)]=0.
    r[dnr.isna()&(day>3)]=0.; r[dnr.isna()&(day<3)]=1.
    X['dnr3']=r
    return X
def score(m,X):
    """Average of a spline logistic regression and a set of small decision trees, both stored in model.json."""
    X=X[m['cols']]; V=X.values.astype(float); ix={c:i for i,c in enumerate(m['cols'])}
    z=np.full(len(V),m['b0'])
    for t,w in zip(m['lin'],m['coef']):
        v=V[:,ix[t[0]]]; v=np.where(np.isnan(v),m['fill'][t[0]],v)
        if t[1]=='clip': v=(np.clip(v,t[2],t[3])-t[4])/t[5]
        elif t[1]=='hinge': v=np.maximum(np.clip(v,t[2],t[3])-t[4],0)/t[5]
        z+=w*v
    g=np.zeros(len(V))
    for T in m['trees']:
        stack=[(0,np.arange(len(V)))]
        while stack:
            i,rows=stack.pop(); n=T[i]
            if len(n)==1: g[rows]+=n[0]; continue
            v=V[rows,n[0]]; left=np.where(np.isnan(v),bool(n[2]),v<=n[1])
            stack+=[(n[3],rows[left]),(n[4],rows[~left])]
    return (1/(1+np.exp(-z))+1/(1+np.exp(-g)))/2
