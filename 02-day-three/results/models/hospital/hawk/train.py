"""Rebuilds model.joblib from patients.csv and prints the cross-checked quality."""
import joblib, numpy as np, pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge, LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from features import build, read

def model():
    return make_pipeline(StandardScaler(), IterativeImputer(BayesianRidge(), max_iter=8, random_state=0),
                         StandardScaler(), LogisticRegression(C=0.03, max_iter=2000))

d = read('patients.csv')
days = (pd.to_datetime(d.last_news_date) - pd.to_datetime(d.arrival_date)).dt.days
# Nobody was lost to follow-up before day 182, so every patient has a known answer.
assert not (d.death_date.isna() & (days < 182)).any()
y = (d.death_date.isna() | (days > 182)).astype(int).values
X = build(d)
aucs, accs = [], []
for seed in range(3):
    p = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=100 + seed).split(X, y):
        p[te] = model().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    aucs.append(roc_auc_score(y, p)); accs.append(accuracy_score(y, p >= .5))
print('AUC %.4f  accuracy %.4f' % (np.mean(aucs), np.mean(accs)))
joblib.dump({'model': model().fit(X, y), 'columns': list(X.columns), 'low': X.min(), 'high': X.max()}, 'model.joblib')
