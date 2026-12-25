"""Check the model honestly, then fit it on all patients and save it. Run: python3 train.py"""
import joblib, warnings
import numpy as np, pandas as pd
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from features import make_features
warnings.filterwarnings('ignore')

d = pd.read_csv('patients.csv')
days = (pd.to_datetime(d.death_date) - pd.to_datetime(d.arrival_date)).dt.days
y = (~(days <= 182)).astype(int).values  # 1 = alive after 182 days from arrival
X = make_features(d)
model = make_pipeline(IterativeImputer(max_iter=5, random_state=0), StandardScaler(),
                      LogisticRegression(alpha=20, max_iter=3000))
p = cross_val_predict(model, X, y, cv=StratifiedKFold(10, shuffle=True, random_state=7), method='predict_proba')[:, 1]
print('cross-validated AUC %.4f accuracy %.4f' % (roc_auc_score(y, p), ((p > .5) == y).mean()))
rng = np.random.default_rng(0)
print('95%% interval', np.percentile([roc_auc_score(y[i], p[i]) for i in rng.integers(0, len(y), (500, len(y)))], [2.5, 97.5]).round(3))
old = (d.arrival_date < '2023-01-01').values
q = model.fit(X[old], y[old]).predict_proba(X[~old])[:, 1]
print('train 2021-22, test 2023+: AUC %.4f accuracy %.4f' % (roc_auc_score(y[~old], q), ((q > .5) == y[~old]).mean()))
print(pd.DataFrame({'p': p, 'y': y}).groupby(pd.cut(p, np.linspace(0, 1, 11))).agg(['mean', 'size']).round(3).to_string())
for c in ['main_problem', 'lives', 'sex', 'palliative_team', 'age']:
    k = pd.cut(d.age, [0, 60, 75, 85, 200]) if c == 'age' else d[c]
    for g in k.dropna().unique():
        m = (k == g).values
        print('%-16s %-16s n=%d AUC %.3f acc %.3f mean predicted %.2f actual %.2f' % (c, g, m.sum(), roc_auc_score(y[m], p[m]), ((p[m] > .5) == y[m]).mean(), p[m].mean(), y[m].mean()))
joblib.dump(model.fit(X, y), 'model.joblib')
