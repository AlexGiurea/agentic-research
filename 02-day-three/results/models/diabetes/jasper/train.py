import os, sys, json, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
from predict import build_features, _expired_mask, _clean_code

HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS = dict(learning_rate=0.02, num_leaves=15, min_child_samples=200, feature_fraction=0.6,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, cat_smooth=50,
              min_data_per_group=200, cat_l2=10, max_cat_threshold=32)
N_TREES_HOLDOUT = 600   # chosen by inner group CV on the training part
N_TREES_FINAL = 660     # ~10% more rows in the final fit

raw_all = pd.read_csv(os.path.join(HERE, 'patients.csv'), dtype=str, keep_default_na=False)
y_all = (raw_all['readmitted'] == '<30').astype(int).values
keep = ~_expired_mask(raw_all)
raw = raw_all[keep].reset_index(drop=True)
y = y_all[keep]
groups = raw['patient_nbr'].values
X = build_features(raw)
cats = {}
for c in X.columns:
    if X[c].dtype == object or str(X[c].dtype) in ('str', 'string') or X[c].dtype.name in ('string', 'str'):
        X[c] = X[c].astype(str)
        cats[c] = sorted(X[c].unique().tolist())
        X[c] = pd.Categorical(X[c], categories=cats[c])
print('rows used', len(X), 'positive rate', round(y.mean(), 4), flush=True)

# honest holdout: 20% of patients never seen in training
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0).split(X, y, groups=groups))
m = lgb.LGBMClassifier(n_estimators=N_TREES_HOLDOUT, num_threads=1, verbose=-1, random_state=0, **PARAMS)
m.fit(X.iloc[tr], y[tr])
p = m.predict_proba(X.iloc[te])[:, 1]
yt = y[te]
res = dict(auc=roc_auc_score(yt, p), acc50=accuracy_score(yt, p >= 0.5),
           brier=brier_score_loss(yt, p), base_rate=yt.mean(),
           acc_all_no=1 - yt.mean(), brier_base=brier_score_loss(yt, np.full(len(yt), y[tr].mean())),
           mean_pred=p.mean(), n_test=len(yt))
# calibration in deciles
dec = pd.qcut(p, 10, labels=False, duplicates='drop')
cal = pd.DataFrame({'p': p, 'y': yt, 'd': dec}).groupby('d').agg(n=('y', 'size'), pred=('p', 'mean'), obs=('y', 'mean'))
# lift: share of readmissions in top 10% / 20% predicted
order = np.argsort(-p)
for frac in [0.1, 0.2]:
    k = int(len(p) * frac)
    res[f'readmits_in_top{int(frac*100)}pct'] = yt[order[:k]].sum() / yt.sum()
# tolerance: AUC on bootstrap over patients-level resampling not needed; report fold-level spread via 4 group folds
from sklearn.model_selection import GroupKFold
aucs = []
for a, b in GroupKFold(n_splits=5).split(X, y, groups):
    mm = lgb.LGBMClassifier(n_estimators=N_TREES_HOLDOUT, num_threads=1, verbose=-1, random_state=0, **PARAMS)
    mm.fit(X.iloc[a], y[a])
    aucs.append(roc_auc_score(y[b], mm.predict_proba(X.iloc[b])[:, 1]))
res['cv5_auc_mean'] = float(np.mean(aucs)); res['cv5_auc_sd'] = float(np.std(aucs)); res['cv5_auc_folds'] = [round(a, 4) for a in aucs]
for k, v in res.items():
    print(k, v if isinstance(v, (list, str, int)) else round(float(v), 4), flush=True)
print(cal.round(3).to_string(), flush=True)
json.dump(res, open(os.path.join(HERE, 'holdout_metrics.json'), 'w'), indent=1, default=float)
cal.round(4).to_csv(os.path.join(HERE, 'calibration_holdout.csv'))

# final model on all usable stays
final = lgb.LGBMClassifier(n_estimators=N_TREES_FINAL, num_threads=1, verbose=-1, random_state=0, **PARAMS)
final.fit(X, y)
final.booster_.save_model(os.path.join(HERE, 'model.txt'))
json.dump(cats, open(os.path.join(HERE, 'categories.json'), 'w'))
print('saved model', flush=True)
