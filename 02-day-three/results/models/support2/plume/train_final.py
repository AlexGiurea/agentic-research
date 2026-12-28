"""Train the final model on all rows of patients.csv and save model.joblib next to predict.py."""
import os, warnings
warnings.filterwarnings('ignore')
import joblib
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import predict as P

HERE = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(os.path.join(HERE, 'patients.csv'), low_memory=False)
y = (d['d.time'] >= 182).astype(int).values
cat_levels = {c: sorted(d[c].dropna().astype(str).str.strip().unique().tolist()) for c in P.CAT_COLS}
raw_in = d.drop(columns=[c for c in P.OUTCOME_COLS if c in d.columns])
cl = P.clean(raw_in, cat_levels)

lgbm = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.02, num_leaves=7, min_child_samples=60,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                          n_jobs=1, verbose=-1, random_state=0)
lgbm.fit(cl[P.NUM_COLS + P.CAT_COLS], y)

parts = [cl[P.NUM_COLS].astype(float)] + [
    pd.get_dummies(cl[c].astype(object).fillna('__missing__'), prefix=c).astype(float) for c in P.CAT_COLS]
X_lin = pd.concat(parts, axis=1)
lin_cols = list(X_lin.columns)
lin = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                    LogisticRegression(C=0.5, max_iter=2000))
lin.fit(X_lin, y)

joblib.dump({'cat_levels': cat_levels, 'lgb': lgbm, 'lin': lin, 'lin_cols': lin_cols},
            os.path.join(HERE, 'model.joblib'))
print('saved model.joblib; linear columns:', len(lin_cols))
