"""Fit the 6-month survival model on patients.csv and save model.json (run once; predict.py only reads model.json)."""
import sys, json, os, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
HERE = '/srv/b/holly'
sys.path.insert(0, HERE)
from predict import features, LOG_COLS
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss

raw = pd.read_csv(os.path.join(HERE, 'patients.csv'), dtype=str, keep_default_na=False)
ev = pd.read_csv(os.path.join(HERE, 'patients.csv'), usecols=['arrival_date', 'death_date'])
arrival = pd.to_datetime(ev.arrival_date); death = pd.to_datetime(ev.death_date)
days_to_death = (death - arrival).dt.days
y = (death.isna() | (days_to_death > 182)).astype(int).values   # 1 = alive at 182 days
X = features(raw)
print('rows', len(y), 'alive share', y.mean().round(3), 'features', X.shape[1])

def fit_model(Xtr, ytr, C=0.1):
    cols = list(Xtr.columns)
    medians = {c: float(Xtr[c].median()) for c in cols}
    missing_flag_cols = [c for c in cols if Xtr[c].isna().any()]
    Xi = Xtr.copy()
    flags = {c + '__missing': Xtr[c].isna().astype(float) for c in missing_flag_cols}
    for c, med in medians.items():
        Xi[c] = Xi[c].fillna(med)
    Xi = Xi.astype(float).fillna(0.0)
    for name, vals in flags.items():
        Xi[name] = vals
    scaler = StandardScaler().fit(Xi.values)
    lr = LogisticRegression(C=C, max_iter=5000).fit(scaler.transform(Xi.values), ytr)
    return dict(columns=cols, medians=medians, missing_flag_cols=missing_flag_cols,
                final_columns=list(Xi.columns), scaler_mean=scaler.mean_.tolist(),
                scaler_scale=scaler.scale_.tolist(), coef=lr.coef_[0].tolist(),
                intercept=float(lr.intercept_[0]), C=C)

if __name__ == '__main__':
    from predict import apply_model
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(y)); cut = int(0.8 * len(y))
    tr, te = idx[:cut], idx[cut:]
    m_tr = fit_model(X.iloc[tr].reset_index(drop=True), y[tr])
    p_te = apply_model(X.iloc[te].reset_index(drop=True), m_tr)
    print('holdout AUC %.4f acc %.4f brier %.4f' % (roc_auc_score(y[te], p_te), accuracy_score(y[te], p_te >= .5), brier_score_loss(y[te], p_te)))
    # calibration on holdout
    bins = pd.qcut(p_te, 5, duplicates='drop')
    print(pd.DataFrame({'pred': p_te, 'obs': y[te], 'bin': bins}).groupby('bin', observed=True).mean().round(3).to_string())
    model = fit_model(X, y)
    with open(os.path.join(HERE, 'model.json'), 'w') as fh:
        json.dump(model, fh)
    print('saved model.json; n coef', len(model['coef']))
