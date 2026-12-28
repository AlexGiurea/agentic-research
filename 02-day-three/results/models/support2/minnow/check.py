# Honest test: every patient is scored by a model that never saw them. Also measures what matters most.
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score
from model import Ensemble, features, CATS
d = pd.read_csv('patients.csv'); X = features(d)
days, died = d['d.time'].values, d.death.values
y = (~((died == 1) & (days <= 182))).astype(int)
def cols(*names):
    return [c for n in names for c in X.columns if c == n or (n in CATS and c.startswith(n + '_'))]
groups = {'type of illness': cols('dzgroup', 'dzclass'), 'age': cols('age'), 'cancer': cols('ca'),
    'overall sickness score (aps)': cols('aps'), 'coma score': cols('scoma'), 'daily-living ability': cols('adlp', 'adls', 'adlsc'),
    'other long-term illnesses': cols('num.co', 'diabetes', 'dementia'), 'days in hospital before study': cols('hday'),
    'blood pressure, heart, breathing, temperature': cols('meanbp', 'hrt', 'resp', 'temp', 'pafi'),
    'blood and urine tests': cols('wblc', 'alb', 'bili', 'crea', 'sod', 'ph', 'glucose', 'bun', 'urine'),
    'sex, race, income, schooling': cols('sex', 'race', 'income', 'edu')}
p = np.zeros(len(y)); basic = np.zeros(len(y)); drop = {g: [] for g in groups}
rng = np.random.default_rng(0)
keep = cols('age', 'sex', 'dzgroup', 'dzclass', 'ca')
for tr, te in StratifiedKFold(5, shuffle=True, random_state=7).split(X, y):
    m = Ensemble().fit(X.iloc[tr], days[tr], died[tr]); T = X.iloc[te]
    p[te] = m.predict(T)
    B = T.copy(); B[[c for c in X.columns if c not in keep]] = np.nan; basic[te] = m.predict(B)
    for g, c in groups.items():
        S = T.copy(); S[c] = S[c].values[rng.permutation(len(S))]
        drop[g].append(roc_auc_score(y[te], p[te]) - roc_auc_score(y[te], m.predict(S)))
for n, q in (('full', p), ('basics only', basic)):
    print(n, 'auc', roc_auc_score(y, q), 'acc', accuracy_score(y, q > .5), 'mean pred', q.mean(), 'true', y.mean())
    print(pd.DataFrame({'y': y, 'p': q}).groupby(pd.cut(q, [0, .2, .4, .6, .8, 1])).agg(n=('y', 'size'), said=('p', 'mean'), was=('y', 'mean')))
print('baseline acc', max(y.mean(), 1 - y.mean()))
for g in sorted(drop, key=lambda g: -np.mean(drop[g])): print(f'{g:50s}{np.mean(drop[g]):.4f}')
t = d.assign(alive=y, pred=p)
for c in ['dzgroup', 'ca', pd.cut(d.age, [0, 50, 65, 75, 85, 120]), pd.cut(d.scoma, [-1, 0, 40, 100]), pd.cut(d.aps, [0, 25, 40, 60, 200]), pd.cut(d.adlsc, [-1, .5, 2, 4, 8]), 'sex', 'race']:
    print(t.groupby(c)[['alive', 'pred']].mean().join(t.groupby(c).size().rename('n')))
print('right by group', t.groupby('dzgroup').apply(lambda g: (roc_auc_score(g.alive, g.pred), accuracy_score(g.alive, g.pred > .5))))
