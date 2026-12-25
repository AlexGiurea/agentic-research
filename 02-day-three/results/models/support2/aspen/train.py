"""python3 train.py  -> tests on a locked-away 20% of patients, then trains on everyone and saves model.joblib"""
import os; os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score as auc, accuracy_score as acc, brier_score_loss as brier
from model_lib import Blend, blanked
here = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(os.path.join(here,'patients.csv')); y = (d['d.time'] >= 182).astype(int).values
tr, te = train_test_split(np.arange(len(d)), test_size=.2, stratify=y, random_state=11)
m = Blend().fit(d.iloc[tr]); D = d.iloc[te].reset_index(drop=True); yt = y[te]; p = m.predict(D)
show = lambda n, q: print(f'{n:32s} auc {auc(yt,q):.4f} acc {acc(yt,q>.5):.4f} brier {brier(yt,q):.4f}', flush=True)
show('held-out 20%', p)
r = np.random.default_rng(1); b = [auc(yt[i], p[i]) for i in (r.integers(0,len(yt),len(yt)) for _ in range(500))]
print('auc 95% range', np.percentile(b,[2.5,97.5]).round(3))
later = ['death','hospdead','slos','d.time','charges','totcst','totmcst','avtisst','sfdm2']
show('later-known columns blank', m.predict(D.assign(**{c: np.nan for c in later})))
show('those + dnr columns blank', m.predict(D.assign(**{c: np.nan for c in later+['dnr','dnrday']})))
show('random 0-50% cells blank', m.predict(blanked(D, r)))
print(pd.DataFrame(dict(y=yt,p=p)).groupby(pd.cut(p,[0,.2,.4,.6,.8,1])).agg(['mean','size']).round(3))
groups = {'age':['age'],'main illness':['dzgroup','dzclass'],'cancer':['ca'],'coma score':['scoma'],'overall sickness score (aps)':['aps'],
 'daily activities':['adlp','adls','adlsc'],'DNR by day 3':['dnr','dnrday'],'kidneys (crea,bun,urine)':['crea','bun','urine'],
 'liver (bili)':['bili'],'albumin':['alb'],'lungs (pafi,resp,ph)':['pafi','resp','ph'],'bp/heart rate':['meanbp','hrt'],
 'other illnesses, diabetes, dementia':['num.co','diabetes','dementia'],'days in hospital before':['hday'],'temp/wblc/sod/glucose':['temp','wblc','sod','glucose'],'sex':['sex'],'education':['edu']}
imp = {}
for g, c in groups.items():
    v = []
    for _ in range(8):
        E = D.copy(); E[c] = D[c].iloc[r.permutation(len(D))].values; v.append(auc(yt,p)-auc(yt,m.predict(E)))
    imp[g] = np.mean(v)
print(pd.Series(imp).sort_values(ascending=False).round(4))
joblib.dump(Blend().fit(d), os.path.join(here,'model.joblib'), compress=3)
