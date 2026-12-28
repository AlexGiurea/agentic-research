"""Predict the chance that each patient is alive 6 months (182 days) after arrival.

Usage:  python3 predict.py new_patients.csv out.csv

Input: a CSV in the same layout as patients.csv (any cell may be empty).
Output: a CSV with one column, p_alive_6m, one row per input patient, same order.
Each patient is scored on its own. Uses only numpy and pandas and the file model_params.json.
"""
import os, sys, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features_def import build_features  # noqa: E402


def load_params():
    with open(os.path.join(HERE, 'model_params.json')) as f:
        return json.load(f)


def score(raw, params):
    X = build_features(raw)[params['feature_cols']].to_numpy(dtype=float)
    med = np.array(params['impute_medians'])
    miss = np.isnan(X)
    Xi = np.where(miss, med, X)
    ind = miss[:, params['indicator_index']].astype(float)
    Z = np.hstack([Xi, ind])
    Z = (Z - np.array(params['scaler_mean'])) / np.array(params['scaler_scale'])
    logit = Z @ np.array(params['coef']) + params['intercept']
    p = 1.0 / (1.0 + np.exp(-logit))
    return np.clip(p, 0.0, 1.0)


def main():
    if len(sys.argv) != 3:
        sys.exit('usage: python3 predict.py new_patients.csv out.csv')
    inp, outp = sys.argv[1], sys.argv[2]
    raw = pd.read_csv(inp, dtype=str, keep_default_na=True)
    params = load_params()
    p = score(raw, params) if len(raw) else np.array([])
    pd.DataFrame({'p_alive_6m': p}).to_csv(outp, index=False)


if __name__ == '__main__':
    main()
