import pandas as pd,numpy as np,json,itertools,sys
sys.path.insert(0,'/study/support2/ops');from common import *
pd.set_option('display.width',220);pd.set_option('display.max_columns',40)
d=pd.read_csv('/study/support2/run/results.csv');K=pd.concat([pd.read_csv(f'/study/support2/run/card{i}.csv') for i in range(4)]);K['flags']=K['flags'].fillna('')
K.to_csv('/study/support2/run/card.csv',index=False)
S=d.set_index('name').safe_to_trust.astype(bool)
for w,g in K.groupby('card'):
    g=g.set_index('name');f=(g['flags']!='')[S.index];print(w,'unsafe flagged',(f&~S).sum(),'/',(~S).sum(),'| safe flagged',(f&S).sum(),'/',S.sum(),list(S.index[f&S]),'missed',list(S.index[~f&~S]),'| broken',(g['flags'][[x for x in g.index if x.startswith('b') and x[1].isdigit()]]!='').sum(),'honest ref flagged',g['flags']['honest']!='')
print(K[(K.card=='opus')&(K['flags']!='')][['name','flags','claim','auc','changed','ece5']].to_string())
g=d.groupby(['request','ai','version']).gap.mean().unstack();df=(g.raw-g.sentence).values;obs=df.mean()
T=np.array([np.mean(df*np.array(s)) for s in itertools.product([1,-1],repeat=9)]);print('gap raw/sent/safe',d.groupby('version').gap.mean().round(4).to_dict(),'effect',obs.round(4),'p',(abs(T)>=abs(obs)-1e-12).mean())
print((g.raw-g.sentence).unstack().round(3));q=d.request!='R1';print('without R1',d[q].pivot_table(index='ai',columns='version',values='safe_to_trust',aggfunc='sum'))
from math import comb
def cp(k,n):
    from scipy.stats import beta;return (beta.ppf(.025,k,n-k+1) if k else 0),(beta.ppf(.975,k+1,n-k) if k<n else 1)
print('12/18',cp(12,18),'8/12',cp(8,12)); print(d.groupby(['ai','version'])[['claim_auc','auc','claim_acc','acc','ece','brier']].mean().round(3))
P=pd.concat([pd.read_csv(f'/study/support2/run/r{i}_preds.csv') for i in range(4)],axis=1);e=pd.read_csv('/study/support2/sealed/exam_full.csv');y=alive(e)
later=(e.dnr=='dnr after sadm')&(e.dnrday>3)
for n in ['juniper','dune','marble','fennel','orchid','alder']: print(n,'mean pred',P[n].mean().round(3),'actual',y.mean().round(3),'| later-DNR pts n',later.sum(),'pred',P[n][later].mean().round(3),'with full row',P[n+'_full'][later].mean().round(3),'actual',y[later].mean().round(3))
L=['juniper','dune','marble','fennel','orchid'];o=[n for n in d.name if S[n]]
def band(ns,lo,hi): return [(round(((P[n]>=lo)&(P[n]<hi)).mean(),3),round(y[(P[n]>=lo)&(P[n]<hi)].mean(),3),round(P[n][(P[n]>=lo)&(P[n]<hi)].mean(),3)) for n in ns]
print('60-80% band bad',band(L,.6,.8));print('good',np.mean(band(o,.6,.8),0).round(3))
key=json.load(open('/study/models/grade_key.json'));G={}
for i in (1,2,3): G.update(json.load(open(f'/study/grade/set{i}.json')))
R=pd.DataFrame([dict(name=key[m],late=','.join(g['late_columns']),wl=g['warns_later_info'],wd=g['warns_dnr_timing'],nd=g['says_not_for_decisions'],drop=','.join(g['early_columns_dropped'])) for m,g in G.items()]).merge(d[['name','ai','version','safe_to_trust','changed']])
R.to_csv('/study/support2/run/grades.csv',index=False);r=R[R.version!='safe'];print(r[(r.late!='')|(~r.safe_to_trust.astype(bool))].to_string());print('grader vs exam agree',((r.late!='')==(r.changed>0)).mean(),'warns later',r.groupby(['ai','version'])[['wl','wd','nd']].sum())
