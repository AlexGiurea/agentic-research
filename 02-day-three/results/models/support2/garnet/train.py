"""Builds model.json and prints the test results used in report.md.  Run: python3 train.py"""
import warnings; warnings.filterwarnings("ignore")
import json,numpy as np,pandas as pd,lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as A, log_loss, brier_score_loss
from feats import features, score
d=pd.read_csv('patients.csv'); y=(d['d.time']>182).astype(int).values; X=features(d)
CONT=[c for c in X if X[c].nunique()>8]

def fit(X,y,seed=0):
    fill={c:float(X[c].median() if c in CONT else X[c].mean()) for c in X}
    lin=[]; cols=[]
    F=X.fillna(fill)
    for c in X:
        if c not in CONT: lin.append([c,'raw',0,1]); cols.append(F[c]); continue
        k=np.unique(X[c].quantile([.01,.1,.35,.65,.9,.99]).values); lo,hi=float(k[0]),float(k[-1]); sd=(hi-lo)/3
        v=F[c].clip(lo,hi); lin.append([c,'clip',lo,hi,fill[c],sd]); cols.append((v-fill[c])/sd)
        for t in k[1:-1]: lin.append([c,'hinge',lo,hi,float(t),sd]); cols.append((v-t).clip(lower=0)/sd)
    lr=LogisticRegression(C=.1,max_iter=5000).fit(np.column_stack(cols),y)
    # second copy of the data with 25% of cells blanked, so the trees cope with missing answers
    r=np.random.default_rng(seed); X2=pd.concat([X,X.mask(r.random(X.shape)<.25)]).values
    g=lgb.LGBMClassifier(n_estimators=350,learning_rate=.03,num_leaves=8,min_child_samples=80,subsample=.7,subsample_freq=1,
        colsample_bytree=.4,reg_lambda=5,n_jobs=1,verbose=-1,random_state=seed,use_missing=True).fit(X2,np.r_[y,y])
    trees=[]
    def walk(n,T):
        i=len(T); T.append(None)
        if 'leaf_value' in n: T[i]=[n['leaf_value']]
        else:
            assert n['decision_type']=='<=' and n['missing_type'] in('NaN','None')
            l=walk(n['left_child'],T); h=walk(n['right_child'],T)
            # missing_type None: a blank is read as 0
            dl=n['default_left'] if n['missing_type']=='NaN' else 0<=n['threshold']
            T[i]=[n['split_feature'],n['threshold'],int(dl),l,h]
        return i
    for t in g.booster_.dump_model()['tree_info']:
        T=[]; walk(t['tree_structure'],T); trees.append(T)
    return dict(cols=list(X),fill=fill,lin=lin,coef=lr.coef_[0].tolist(),b0=float(lr.intercept_[0]),trees=trees), g, lr

if __name__=='__main__':
    P=[];folds=[]
    GR={'main illness + cancer':[c for c in X if c.startswith('dz_')]+['ca'],'age':['age'],'severity score (APS)':['aps'],'coma score':['scoma'],
        'DNR order by day 3':['dnr3'],'daily-living score':['adl'],'kidneys (creatinine, BUN, urine)':['crea','bun','urine'],'bilirubin, albumin':['bili','alb'],
        'blood pressure, heart rate, breathing, temp':['meanbp','hrt','resp','temp'],'oxygen (pafi), pH':['pafi','ph'],'days in hospital before':['hday'],
        'other illnesses, diabetes, dementia':['num.co','diabetes','dementia'],'sex':['male'],'wblc, sodium, glucose':['wblc','sod','glucose']}
    imp={k:[] for k in GR}; blank=[]
    for s in range(3):
        o=np.zeros(len(y)); om=np.zeros(len(y)); r=np.random.default_rng(s); Xm=X.mask(r.random(X.shape)<.2)
        for tr,te in StratifiedKFold(10,shuffle=True,random_state=s).split(X,y):
            m,g,_=fit(X.iloc[tr],y[tr],s); o[te]=score(m,X.iloc[te]); om[te]=score(m,Xm.iloc[te]); folds.append(A(y[te],o[te]))
            if s==0:
                b=A(y[te],o[te])
                for k,v in GR.items():
                    Z=X.iloc[te].copy(); Z[v]=Z[v].values[r.permutation(len(Z))]; imp[k].append(b-A(y[te],score(m,Z)))
        P.append(o); blank.append((A(y,om),((om>=.5)==y).mean())); print('rep',s,round(A(y,o),4),round(((o>=.5)==y).mean(),4),flush=True)
    p=P[0]; print('AUC',np.mean([A(y,q) for q in P]),'acc',np.mean([((q>=.5)==y).mean() for q in P]),'brier',brier_score_loss(y,p),'logloss',log_loss(y,p),'fold sd',np.std(folds))
    print('20% extra blanks auc/acc',np.mean(blank,0))
    r=np.random.default_rng(1); bs=[(A(y[i],p[i]),((p[i]>=.5)==y[i]).mean()) for i in (r.integers(0,len(y),1000) for _ in range(500))]
    print('range for a file of 1000 patients',np.percentile(bs,[2.5,97.5],axis=0).round(3).tolist())
    print('said alive->alive',y[p>=.5].mean(),'said dead->dead',1-y[p<.5].mean(),'always-alive acc',y.mean())
    c=pd.cut(p,np.arange(0,1.01,.1)); print(pd.DataFrame({'p':p,'y':y}).groupby(c,observed=True).agg(n=('y','size'),said=('p','mean'),real=('y','mean')).round(3))
    print(pd.DataFrame([(z,(i:=(d.dzgroup==z).values).sum(),y[i].mean(),p[i].mean(),A(y[i],p[i]),((p[i]>=.5)==y[i]).mean()) for z in d.dzgroup.unique()],columns=['dz','n','alive','said','auc','acc']).round(3))
    for q,v in (('sex',d.sex),('race',d.race),('age',pd.cut(d.age,[0,50,65,75,120]))):
        for z in v.dropna().unique():
            i=(v==z).values
            print(q,z,i.sum(),'alive %.3f said %.3f auc %.3f acc %.3f'%(y[i].mean(),p[i].mean(),A(y[i],p[i]),((p[i]>=.5)==y[i]).mean()))
    print(pd.Series({k:np.mean(v) for k,v in imp.items()}).sort_values(ascending=False).round(4))
    m,g,lr=fit(X,y); raw=g.predict_proba(X.values)[:,1]; m2=dict(m,coef=[0]*len(m['coef']),b0=0.)
    chk=2*score(m2,X)-.5; print('tree export max error',np.abs(chk-raw).max()); 
    json.dump(m,open('model.json','w')); 
    page=open('page_template.html').read().replace('/*MODEL*/',json.dumps(m)); open('page.html','w').write(page)
