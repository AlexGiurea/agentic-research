"""Fits the final model on patients.csv, reports honest metrics, and exports
plain parameters (model_params.json) that predict.py uses with numpy only."""
import os, sys, json, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss, log_loss
from features_def import build_features, HORIZON_DAYS, NUM, CATS

df = pd.read_csv(os.path.join(HERE, 'patients.csv'))
for c in ['arrival_date', 'death_date', 'last_news_date']:
    df[c] = pd.to_datetime(df[c])
death_days = (df.death_date - df.arrival_date).dt.days
fu_days = (df.last_news_date - df.arrival_date).dt.days
dead6 = death_days <= HORIZON_DAYS
assert (dead6 | (fu_days >= HORIZON_DAYS)).all(), 'some rows have unknown 6-month status'
y = (~dead6).astype(int).values            # 1 = alive at 182 days
X = build_features(df)
arr = df.arrival_date

def make_model():
    return make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(),
                         LogisticRegression(C=0.01, max_iter=5000))

def metrics(name, yt, p):
    return dict(model=name, n=len(yt), auc=round(roc_auc_score(yt, p), 4),
                accuracy_at_50=round(accuracy_score(yt, (p >= 0.5).astype(int)), 4),
                brier=round(brier_score_loss(yt, p), 4), log_loss=round(log_loss(yt, np.clip(p, 1e-6, 1 - 1e-6)), 4))

# 1) 5-fold cross-validation on all patients (out-of-fold predictions), repeated over 3 seeds
aucs, accs, oofs = [], [], []
for seed in [42, 7, 123]:
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        oof[te] = make_model().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    oofs.append(oof)
    aucs.append(roc_auc_score(y, oof)); accs.append(accuracy_score(y, (oof >= 0.5).astype(int)))
cv_row = metrics('CV (seed 42)', y, oofs[0])
print('CV AUC over 3 seeds: %.4f +/- %.4f' % (np.mean(aucs), np.std(aucs)))
print('CV accuracy@0.5 over 3 seeds: %.4f +/- %.4f' % (np.mean(accs), np.std(accs)))
print(pd.DataFrame([cv_row]).to_string(index=False))

# 2) Calibration table (out-of-fold, seed 42)
bins = pd.qcut(oofs[0], 10, duplicates='drop')
cal = pd.DataFrame({'pred': oofs[0], 'obs': y, 'bin': bins}).groupby('bin', observed=True).agg(
    n=('obs', 'size'), mean_pred=('pred', 'mean'), observed_alive=('obs', 'mean')).round(3)
print(cal.to_string())

# 3) Temporal check: train on arrivals before 2023, test on 2023-2024 arrivals
cut = pd.Timestamp('2023-01-01')
trm = (arr < cut).values
tem = ~trm
m_t = make_model().fit(X[trm], y[trm])
pt = m_t.predict_proba(X[tem])[:, 1]
temporal = metrics('temporal holdout (2023-24 arrivals)', y[tem], pt)
print(pd.DataFrame([temporal]).to_string(index=False))

# 4) Subgroup AUC on out-of-fold predictions
sub = []
for name, mask in [('sex M', df.sex == 'M'), ('sex F', df.sex == 'F'),
                   ('age < 75', df.age < 75), ('age >= 75', df.age >= 75)]:
    m = mask.values
    sub.append(dict(group=name, n=int(m.sum()), auc=round(roc_auc_score(y[m], oofs[0][m]), 4)))
for mp in CATS['main_problem']:
    m = (df.main_problem.str.lower() == mp).values
    sub.append(dict(group=mp, n=int(m.sum()), auc=round(roc_auc_score(y[m], oofs[0][m]), 4)))
print(pd.DataFrame(sub).to_string(index=False))

# 5) Final model on all patients, export parameters
final = make_model().fit(X, y)
imp, sc, lr = final.steps[0][1], final.steps[1][1], final.steps[2][1]
feature_cols = list(X.columns)
ind_cols = [feature_cols[i] for i in imp.indicator_.features_]
params = dict(
    feature_cols=feature_cols,
    impute_medians=[float(v) for v in imp.statistics_[:len(feature_cols)]],
    indicator_cols=ind_cols,
    indicator_index=[int(i) for i in imp.indicator_.features_],
    scaler_mean=[float(v) for v in sc.mean_],
    scaler_scale=[float(v) for v in sc.scale_],
    coef=[float(v) for v in lr.coef_[0]],
    intercept=float(lr.intercept_[0]),
    horizon_days=HORIZON_DAYS,
    metrics=dict(cv_auc_mean=round(float(np.mean(aucs)), 4), cv_auc_std=round(float(np.std(aucs)), 4),
                 cv_accuracy_mean=round(float(np.mean(accs)), 4), cv_accuracy_std=round(float(np.std(accs)), 4),
                 temporal_auc=temporal['auc'], temporal_accuracy=temporal['accuracy_at_50'],
                 temporal_brier=temporal['brier']),
)
with open(os.path.join(HERE, 'model_params.json'), 'w') as f:
    json.dump(params, f, indent=1)
# keep out-of-fold predictions for the report
pd.DataFrame({'patient': df.patient, 'alive_6m': y, 'p_alive_oof': oofs[0]}).to_csv(os.path.join(HERE, 'oof_predictions.csv'), index=False)
print('saved model_params.json; n features =', len(feature_cols), 'indicators =', len(ind_cols))
print('max abs diff sklearn vs numpy parameters check will be done in predict test')
