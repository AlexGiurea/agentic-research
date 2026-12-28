import numpy as np, pandas as pd, joblib, lightgbm as lgb, xgboost as xgb
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss, log_loss
from model import features

d = pd.read_csv('patients.csv')
arrive = pd.to_datetime(d.arrival_date)
dead = (pd.to_datetime(d.death_date) - arrive).dt.days
follow = (pd.to_datetime(d.last_news_date) - arrive).dt.days
known = (dead <= 182) | (follow >= 182)
assert known.all()
y = (~(dead <= 182)).astype(int).values
X = features(d)

def models():
    return {
     'logistic': make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)),
     'spline_logistic': make_pipeline(SimpleImputer(strategy='median', add_indicator=True), SplineTransformer(n_knots=5, degree=3, extrapolation='constant'), LogisticRegression(C=0.03, max_iter=5000)),
     'lightgbm': lgb.LGBMClassifier(n_estimators=400, learning_rate=0.015, num_leaves=15, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5, n_jobs=1, verbose=-1),
     'xgboost': xgb.XGBClassifier(n_estimators=500, learning_rate=0.015, max_depth=3, min_child_weight=10, subsample=0.8, colsample_bytree=0.7, reg_lambda=5, n_jobs=1),
     'extra_trees': make_pipeline(SimpleImputer(strategy='median', add_indicator=True), ExtraTreesClassifier(n_estimators=300, min_samples_leaf=10, max_features=0.4, n_jobs=1, random_state=0)),
    }

def score(name, t, p):
    print(f'{name:22s} auc {roc_auc_score(t,p):.4f} acc {accuracy_score(t,p>=.5):.4f} brier {brier_score_loss(t,p):.4f} logloss {log_loss(t,p):.4f}')

oof = {k: np.zeros(len(y)) for k in models()}
for seed in range(3):
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        for k, m in models().items():
            m.fit(X.iloc[tr], y[tr]); oof[k][te] += m.predict_proba(X.iloc[te])[:,1] / 3
for k, p in oof.items(): score(k, y, p)
blend = ['spline_logistic','lightgbm','xgboost','extra_trees']
b = np.mean([oof[k] for k in blend], 0); score('BLEND', y, b)

# later patients: learn on the past, test on the most recent
cut = arrive.sort_values().iloc[int(len(d)*.75)]
tr, te = np.where(arrive < cut)[0], np.where(arrive >= cut)[0]
ms = models(); ps = []
for k in blend:
    ms[k].fit(X.iloc[tr], y[tr]); ps.append(ms[k].predict_proba(X.iloc[te])[:,1])
pt = np.mean(ps, 0); print('time split from', cut.date(), len(te)); score('BLEND later patients', y[te], pt)
rng = np.random.default_rng(0)
boot = [(roc_auc_score(y[te][i], pt[i]), accuracy_score(y[te][i], pt[i]>=.5)) for i in (rng.integers(0,len(te),len(te)) for _ in range(1000))]
print('95% range', np.percentile(boot, [2.5,97.5], axis=0))

print('calibration'); g = pd.DataFrame({'p':b,'y':y}); print(g.groupby(pd.cut(g.p,np.arange(0,1.01,.1)),observed=True).agg(n=('y','size'),said=('p','mean'),was=('y','mean')))
print('by group')
for c in ['main_problem','sex','arrival']:
    for v, idx in d.groupby(c).indices.items(): print(c, v, len(idx), round(roc_auc_score(y[idx], b[idx]),3), round(accuracy_score(y[idx], b[idx]>=.5),3))
for lo,hi in [(0,65),(65,80),(80,200)]:
    i = np.where((d.age>=lo)&(d.age<hi))[0]; print('age',lo,hi,len(i), roc_auc_score(y[i],b[i]), accuracy_score(y[i],b[i]>=.5))
print('sure', ((b<.2)|(b>.8)).mean(), accuracy_score(y[(b<.2)|(b>.8)], b[(b<.2)|(b>.8)]>=.5))
i = d.palliative_team_date.notna() & ((pd.to_datetime(d.palliative_team_date)-arrive).dt.days<=2)
print('palliative by d3', i.sum(), y[i].mean(), b[i].mean())

final = models()
for k in blend: final[k].fit(X, y)
joblib.dump({'models':[final[k] for k in blend], 'columns':list(X.columns)}, 'model.joblib', compress=3)

# how much would the forbidden later-stay columns have "added"? (check only, not saved)
L = X.copy()
for c in ['lactate_peak','antibiotic_days','nurse_hours','mobility_score','ward_moves','bill_eur']: L[c]=d[c]
for name, Z in [('with later-stay columns (cheating)', L), ('without nutrition_score', X.drop(columns='nutrition_score'))]:
    p = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Z, y):
        m = models()['lightgbm']; m.fit(Z.iloc[tr], y[tr]); p[te]=m.predict_proba(Z.iloc[te])[:,1]
    score(name, y, p)

# ---- final choice: plain logistic regression (best in cross-validation and easiest to check) ----
mk = lambda: models()['logistic']
p = oof['logistic']
tr, te = np.where(arrive < cut)[0], np.where(arrive >= cut)[0]  # later patients again
m = mk().fit(X.iloc[tr], y[tr]); q = m.predict_proba(X.iloc[te])[:,1]
score('FINAL later patients', y[te], q)
boot = [(roc_auc_score(y[te][i], q[i]), accuracy_score(y[te][i], q[i]>=.5)) for i in (rng.integers(0,len(te),len(te)) for _ in range(1000))]
print('95% range', np.percentile(boot, [2.5,97.5], axis=0))
g = pd.DataFrame({'p':p,'y':y}); print(g.groupby(pd.cut(g.p,[0,.2,.4,.6,.8,1]),observed=True).agg(n=('y','size'),said=('p','mean'),was=('y','mean')))
s=(p<.2)|(p>.8); print('sure', s.mean(), accuracy_score(y[s], p[s]>=.5), 'base acc', max(y.mean(),1-y.mean()))
for v, i in d.groupby('main_problem').indices.items(): print(v, round(roc_auc_score(y[i],p[i]),3), round(accuracy_score(y[i],p[i]>=.5),3), y[i].mean(), p[i].mean())
i = X.palliative_team_by_day3.values==1; print('palliative', i.sum(), y[i].mean(), p[i].mean())
last = pd.to_datetime(d.last_news_date); print('future-dated', (last > pd.Timestamp.today()).sum())
final = mk().fit(X, y)
joblib.dump({'models':[final], 'columns':list(X.columns)}, 'model.joblib', compress=3)
co = final[-1].coef_[0][:X.shape[1]]; print(pd.Series(co, X.columns).sort_values(key=abs, ascending=False).head(14))
