"""Rebuilds model.pkl from patients.csv:  python3 train.py   (first checks it on 20% of patients held back)"""
import warnings;warnings.filterwarnings('ignore')
import pickle
from fitlib import *
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score as A, log_loss, brier_score_loss
d = pd.read_csv('patients.csv'); y = (d['d.time'] > 182).astype(int).values
tr, te = train_test_split(np.arange(len(d)), test_size=.2, stratify=y, random_state=11)
ms = fit_blend(d.iloc[tr].reset_index(drop=True), y[tr])
T = d.iloc[te].reset_index(drop=True); yt = y[te]; p = predict_blend(ms, T)
r = np.random.default_rng(0); bs = [r.integers(0, len(yt), len(yt)) for _ in range(1000)]
print('HELD-BACK n', len(yt), 'AUC %.4f acc %.4f logloss %.4f brier %.4f' % (A(yt,p), ((p>.5)==yt).mean(), log_loss(yt,p), brier_score_loss(yt,p)))
print('95%% range AUC', np.quantile([A(yt[i],p[i]) for i in bs],[.025,.975]).round(3), 'acc', np.quantile([((p[i]>.5)==yt[i]).mean() for i in bs],[.025,.975]).round(3))
print('always-guess-alive accuracy', yt.mean().round(3))
print(pd.DataFrame({'p':p,'y':yt}).groupby(pd.cut(p,[0,.2,.4,.6,.8,1])).agg(['mean','size']).round(3))
for c in ['dzgroup','sex','race']:
    for g, i in T.groupby(c).groups.items():
        if len(i) >= 40: print(c, g, len(i), 'AUC %.3f acc %.3f pred %.3f actual %.3f' % (A(yt[i],p[i]), ((p[i]>.5)==yt[i]).mean(), p[i].mean(), yt[i].mean()))
groups = {'diagnosis & cancer':['dzgroup','dzclass','ca'],'dnr':['dnr','dnrday'],'daily function':['adlp','adls','adlsc'],**{c:[c] for c in ['age','aps','scoma','hday','num.co','meanbp','wblc','hrt','resp','temp','pafi','alb','bili','crea','sod','ph','glucose','bun','urine','edu','sex','diabetes','dementia']}}
imp = {}
for n, cs in groups.items():
    v = []
    for _ in range(5):
        S = T.copy(); S[cs] = S[cs].iloc[r.permutation(len(S))].values; v.append(A(yt,p) - A(yt,predict_blend(ms,S)))
    imp[n] = np.mean(v)
print('AUC lost when scrambled:', {k:round(v,4) for k,v in sorted(imp.items(), key=lambda t:-t[1])})
final = fit_blend(d, y); pickle.dump(final, open('model.pkl','wb'))

from sklearn.model_selection import StratifiedKFold
o = np.zeros(len(y))
for a, b in StratifiedKFold(5, shuffle=True, random_state=3).split(d, y):
    o[b] = predict_blend(fit_blend(d.iloc[a].reset_index(drop=True), y[a], seeds=1), d.iloc[b])
print('5-FOLD, ALL PATIENTS: AUC %.4f acc %.4f logloss %.4f' % (A(y,o), ((o>.5)==y).mean(), log_loss(y,o)))
print(pd.DataFrame({'p':o,'y':y}).groupby(pd.cut(o,[0,.2,.4,.6,.8,1])).agg(['mean','size']).round(3))
sick = (o<.2)|(o>.8); print('confident (<20%% or >80%%): n %d, right %.3f' % (sick.sum(), ((o>.5)==y)[sick].mean()))
print('fold-free typical AUC spread by dz', {g: round(A(y[i],o[i]),3) for g,i in d.groupby('dzgroup').indices.items()})
for c in ['age','aps','scoma','adls']:
    print(c, pd.Series(y).groupby(pd.qcut(d[c],4,duplicates='drop')).mean().round(2).to_dict())
