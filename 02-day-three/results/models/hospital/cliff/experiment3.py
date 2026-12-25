import os, sys, warnings
os.environ['OMP_NUM_THREADS'] = '1'
warnings.filterwarnings('ignore')
sys.path.insert(0, '/srv/b/cliff')
import numpy as np, pandas as pd
from features import load_raw, make_features, make_label
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
df = load_raw('/srv/b/cliff/patients.csv')
y, usable = make_label(df)
df = df[usable].reset_index(drop=True); y = y[usable].reset_index(drop=True)
X = make_features(df)
skf = StratifiedKFold(5, shuffle=True, random_state=1)
est = lambda: make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(), LogisticRegression(C=0.2, max_iter=3000))
# Columns that are only known after day 3 (excluded from the model)
late = pd.DataFrame({
  'lactate_peak': df.lactate_peak, 'mobility_score': df.mobility_score, 'nurse_hours': df.nurse_hours,
  'antibiotic_days': df.antibiotic_days, 'ward_moves': df.ward_moves, 'bill_eur': df.bill_eur,
  'palliative_any': (df.palliative_team=='yes').astype(float), 'feeding_any': (df.feeding_tube=='yes').astype(float)}, index=X.index)
for c in late.columns:
    p = cross_val_predict(est(), pd.concat([X, late[[c]]], axis=1), y, cv=skf, method='predict_proba')[:, 1]
    print(f'base + {c:18s} AUC {roc_auc_score(y,p):.4f}')
p = cross_val_predict(est(), pd.concat([X, late], axis=1), y, cv=skf, method='predict_proba')[:, 1]
print(f'base + all late cols AUC {roc_auc_score(y,p):.4f}')
