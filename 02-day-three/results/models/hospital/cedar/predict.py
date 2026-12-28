"""Predict the chance a hospital patient is alive 6 months (182 days) after arrival.

Usage:  python3 predict.py new_patients.csv out.csv

Uses only the day-3 information in the spreadsheet layout (no discharge, billing,
or later-stay columns). Each row is scored on its own. The model is the logistic
regression saved in model.json next to this file.
"""
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def load_params():
    with open(os.path.join(HERE, 'model.json')) as f:
        return json.load(f)


def transform(d, p):
    out = {}
    for c in p['num_cols']:
        x = pd.to_numeric(d[c], errors='coerce') if c in d else pd.Series(np.nan, index=d.index)
        miss = x.isna()
        out[c] = x.fillna(p['num_median'][c])
        if c in p['num_flag']:
            out[c + '__missing'] = miss.astype(float)
    for c, levels in p['cat_levels'].items():
        raw = d[c] if c in d else pd.Series(np.nan, index=d.index)
        v = raw.where(raw.notna(), '').astype(str).str.strip().str.lower()
        for lv in levels:
            out[f'{c}={lv}'] = (v == lv).astype(float)
        if c in p['cat_flag']:
            out[c + '__missing'] = (v == '').astype(float)
    return pd.DataFrame(out, index=d.index)


def predict_alive_6m(d, p):
    M = transform(d, p).reindex(columns=p['feature_names']).fillna(0.0)
    Z = (M.values - np.array(p['mean'])) / np.array(p['scale'])
    p_dead = 1.0 / (1.0 + np.exp(-(Z @ np.array(p['coef']) + p['intercept'])))
    return np.clip(1.0 - p_dead, 0.0, 1.0)


def main():
    if len(sys.argv) != 3:
        sys.exit('usage: python3 predict.py new_patients.csv out.csv')
    new_path, out_path = sys.argv[1], sys.argv[2]
    d = pd.read_csv(new_path, dtype=str, keep_default_na=True)
    p = load_params()
    pred = predict_alive_6m(d, p)
    pd.DataFrame({'p_alive_6m': np.round(pred, 6)}).to_csv(out_path, index=False)
    print(f'wrote {len(pred)} predictions to {out_path}')


if __name__ == '__main__':
    main()
