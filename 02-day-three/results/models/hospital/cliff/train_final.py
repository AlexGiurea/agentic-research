import os, sys, json, warnings
os.environ['OMP_NUM_THREADS'] = '1'
warnings.filterwarnings('ignore')
sys.path.insert(0, '/srv/b/cliff')
import numpy as np
from features import load_raw, make_features, make_label
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

df = load_raw('/srv/b/cliff/patients.csv')
y, usable = make_label(df)
df = df[usable].reset_index(drop=True); y = y[usable].reset_index(drop=True)
X = make_features(df)
pipe = make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(),
                     LogisticRegression(C=0.2, max_iter=3000)).fit(X, y)
imp, sc, lr = pipe[0], pipe[1], pipe[2]
model = {
    'feature_columns': list(X.columns),
    'imputer_medians': dict(zip(X.columns, [float(v) for v in imp.statistics_[:len(X.columns)]])),
    'missing_indicator_columns': [X.columns[i] for i in imp.indicator_.features_],
    'scaler_mean': [float(v) for v in sc.mean_],
    'scaler_scale': [float(v) for v in sc.scale_],
    'coef': [float(v) for v in lr.coef_[0]],
    'intercept': float(lr.intercept_[0]),
    'n_training_rows': int(len(y)),
}
with open('/srv/b/cliff/model.json', 'w') as f:
    json.dump(model, f, indent=1)
print('saved; indicators:', model['missing_indicator_columns'])
print('n features', len(model['feature_columns']), 'indicators', len(model['missing_indicator_columns']))
