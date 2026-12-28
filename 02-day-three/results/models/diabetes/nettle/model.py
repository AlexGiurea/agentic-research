import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.preprocessing import OneHotEncoder
from features import CATS
def num_cols(x): return [c for c in x if c not in CATS]
def matrix(x, enc, nums):
    codes = [pd.to_numeric(x[f"diag{i}_code"], errors="coerce").to_numpy(np.float32) for i in (1,2,3)]
    return np.hstack([x[nums].to_numpy(np.float32), np.column_stack(codes), enc.transform(x[CATS])])
def encoder(x):
    return OneHotEncoder(min_frequency=40, handle_unknown="infrequent_if_exist", dtype=np.float32, sparse_output=False).fit(x[CATS])
def new_lgb(seed, trees=600):
    return lgb.LGBMClassifier(n_estimators=trees, learning_rate=.025, num_leaves=15, min_child_samples=80, subsample=.7,
        subsample_freq=1, colsample_bytree=.2, reg_lambda=10, n_jobs=1, verbose=-1, random_state=seed)
def blank_cells(raw, frac, seed):
    r = np.random.default_rng(seed); keep = ["encounter_id","patient_nbr","readmitted"]
    c = [k for k in raw if k not in keep]; out = raw.copy()
    out[c] = raw[c].mask(r.random((len(raw), len(c))) < frac, "")
    return out
