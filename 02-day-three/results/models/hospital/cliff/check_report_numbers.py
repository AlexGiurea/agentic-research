import os, sys, warnings
os.environ['OMP_NUM_THREADS'] = '1'
warnings.filterwarnings('ignore')
sys.path.insert(0, '/srv/b/cliff')
import numpy as np, pandas as pd
from features import load_raw, make_label
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import predict as P
df = load_raw('/srv/b/cliff/patients.csv')
y, u = make_label(df)
d = df[u].reset_index(drop=True); y = y[u].reset_index(drop=True)
from features import make_features
X = make_features(d)
est = make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(), LogisticRegression(C=0.2, max_iter=3000))
p = cross_val_predict(est, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=1), method='predict_proba')[:, 1]
print('OOF AUC %.4f acc %.4f' % (roc_auc_score(y, p), accuracy_score(y, p >= 0.5)))
bins = pd.qcut(p, 10, labels=False, duplicates='drop')
cal = pd.DataFrame({'pred': p, 'obs': y, 'bin': bins}).groupby('bin').mean()
print(cal.round(3).to_string())
print('mean pred %.3f obs %.3f' % (p.mean(), y.mean()))
g = pd.DataFrame({'p': p, 'y': y, 'mp': d.main_problem, 'age80': d.age >= 80, 'sex': d.sex})
for k in ['mp', 'sex']:
    out = {}
    for lv, s in g.groupby(k):
        out[lv] = (len(s), round(roc_auc_score(s.y, s.p), 3), round(accuracy_score(s.y, s.p >= 0.5), 3), round(s.y.mean(), 3))
    print(k, out)
