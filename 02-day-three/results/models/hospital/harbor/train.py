import joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from features import CAT, NUM, prepare

d = pd.read_csv('patients.csv')
T = (pd.to_datetime(d.death_date) - pd.to_datetime(d.arrival_date)).dt.days
F = (pd.to_datetime(d.last_news_date) - pd.to_datetime(d.arrival_date)).dt.days
assert ((T <= 182) | (F >= 182)).all()   # outcome known for everyone
y = (~(T <= 182)).astype(int).values
X = prepare(d)

def model():
    return make_pipeline(ColumnTransformer([
        ('n', make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler()), NUM),
        ('c', OneHotEncoder(handle_unknown='ignore'), CAT)]),
        LogisticRegression(C=0.1, max_iter=5000))

# plain-language groups for "what matters most"
G = {'Age':['age'], 'Main illness':['main_problem'],
 'Other long-term illnesses and medicines':['long_term_conditions','home_medicines'],
 'Independence before the stay (walking, falls, living situation)':['walks_unaided','falls_last_year','lives'],
 'Days in hospital in the past year':['earlier_stay_days'],
 'Nutrition (dietitian score, weight, albumin)':['nutrition_score','weight_kg','albumin_d3'],
 'Breathing (breathing rate, oxygen)':['breaths_d1','breaths_d3','oxygen_d3'],
 'Confusion':['confused_d3'], 'Kidney function':['egfr_d3'],
 'Other blood tests (lactate, haemoglobin, CRP, troponin)':['lactate_d3','haemoglobin_d3','crp_d3','troponin_d1'],
 'Pulse, blood pressure, fever':['pulse_d1','pulse_d3','upper_pressure_d3','fever_days_d1_d3'],
 'Sex and way of arrival':['sex','arrival']}
assert sorted(sum(G.values(), [])) == sorted(NUM + CAT)
day3 = [c for c in NUM+CAT if c.endswith('_d3')]

rng = np.random.default_rng(0)
P = np.zeros(len(y)); Pearly = P.copy(); drop = {k: [] for k in G}; aucs=[]; accs=[]
for seed in range(3):
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        m = model().fit(X.iloc[tr], y[tr]); Xt = X.iloc[te]
        p = m.predict_proba(Xt)[:,1]; base = roc_auc_score(y[te], p)
        if seed == 0:
            P[te] = p
            E = Xt.copy()
            for c in day3: E[c] = 'missing' if c in CAT else np.nan
            Pearly[te] = m.predict_proba(E)[:,1]
        for k, cols in G.items():
            Z = Xt.copy(); Z[cols] = Xt[cols].values[rng.permutation(len(te))]
            Z = Z.astype(X.dtypes.to_dict())
            drop[k].append(base - roc_auc_score(y[te], m.predict_proba(Z)[:,1]))
print('AUC', roc_auc_score(y,P), 'acc', accuracy_score(y,P>.5), 'base rate', y.mean())
print('day-3 blank AUC', roc_auc_score(y,Pearly), accuracy_score(y,Pearly>.5), Pearly.mean())
for k,v in sorted(drop.items(), key=lambda kv:-np.mean(kv[1])): print(f'{np.mean(v):.4f} {k}')
b = np.minimum((P*5).astype(int),4)
for i in range(5): print('band',i, (b==i).sum(), P[b==i].mean(), y[b==i].mean())
for c in ['main_problem','sex']:
    for v in sorted(d[c].unique()):
        s = (d[c]==v).values; print(v, s.sum(), y[s].mean(), P[s].mean(), roc_auc_score(y[s],P[s]), accuracy_score(y[s],P[s]>.5))
for lo,hi in [(0,60),(60,75),(75,85),(85,200)]:
    s=((d.age>=lo)&(d.age<hi)).values; print('age',lo,hi,s.sum(),y[s].mean(),P[s].mean(),roc_auc_score(y[s],P[s]),accuracy_score(y[s],P[s]>.5))
m = model().fit(X, y)
names = m[0].get_feature_names_out()
for n,c in zip(names, m[-1].coef_[0]): print(n, round(c,3))
joblib.dump(m, 'model.joblib')
