"""Train the three models (logistic regression, LightGBM, histogram gradient boosting) and
save them as joblib files next to predict.py. Also prints honest 5-fold cross-validation scores."""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
import lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict import features, NUM, CAT, HERE

df = pd.read_csv(os.path.join(HERE, 'patients.csv'))
y = ((df['death'] == 0) | (df['d.time'] > 182)).astype(int).values  # 1 = alive at 182 days
X = features(df)

def make_pre():
    return ColumnTransformer([
        ('num', make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler()), NUM),
        ('cat', make_pipeline(SimpleImputer(strategy='constant', fill_value='missing'),
                              OneHotEncoder(handle_unknown='ignore')), CAT),
    ])

def make_models():
    return {
        'logreg': make_pipeline(make_pre(), LogisticRegression(C=0.5, max_iter=2000)),
        'lgbm': make_pipeline(make_pre(), lgb.LGBMClassifier(n_estimators=400, learning_rate=0.02, num_leaves=15,
                              min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                              reg_lambda=2.0, n_jobs=1, verbose=-1, random_state=0)),
        'hgb': make_pipeline(make_pre(), HistGradientBoostingClassifier(max_iter=300, learning_rate=0.03,
                              max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0, random_state=0)),
    }

# Honest cross-validation: every patient is predicted by models that never saw them.
skf = StratifiedKFold(5, shuffle=True, random_state=42)
oof = np.zeros(len(y)); per = {k: np.zeros(len(y)) for k in make_models()}
for tr, te in skf.split(X, y):
    for k, m in make_models().items():
        m.fit(X.iloc[tr], y[tr]); per[k][te] = m.predict_proba(X.iloc[te])[:, 1]
oof = np.mean(list(per.values()), axis=0)
for k, p in per.items():
    print(f"{k:7s} AUC {roc_auc_score(y, p):.4f} acc {accuracy_score(y, p >= .5):.4f}")
print(f"ENSEMBLE AUC {roc_auc_score(y, oof):.4f} acc@0.5 {accuracy_score(y, oof >= .5):.4f} "
      f"logloss {log_loss(y, oof):.4f} brier {brier_score_loss(y, oof):.4f}")
# calibration table
bins = pd.qcut(oof, 10, duplicates='drop')
cal = pd.DataFrame({'pred': oof, 'obs': y, 'bin': bins}).groupby('bin', observed=True).mean()
print(cal.round(3).to_string())
# accuracy by disease group (out-of-fold)
g = pd.DataFrame({'dz': df['dzgroup'], 'ok': (oof >= .5) == y, 'y': y})
print(g.groupby('dz').agg(n=('ok', 'size'), acc=('ok', 'mean'), alive=('y', 'mean')).round(3).to_string())

# Final models on all data
models = make_models()
for k, m in models.items():
    m.fit(X, y)
    joblib.dump(m, os.path.join(HERE, f'model_{k}.joblib'))
# which inputs drive the logistic model
lr = models['logreg']
names = lr.named_steps['columntransformer'].get_feature_names_out()
coef = pd.Series(lr.named_steps['logisticregression'].coef_[0], index=names)
print(coef.reindex(coef.abs().sort_values(ascending=False).index).head(20).round(3).to_string())
