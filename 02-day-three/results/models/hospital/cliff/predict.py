"""Predict the chance a patient is alive 182 days after day 3.

Usage: python3 predict.py new_patients.csv out.csv
Uses only the files in this folder (model.json, features.py). Each row is scored on its own.
"""
import os
import sys
import json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import make_features  # noqa: E402

RAW_COLUMNS = None  # filled from patients.csv header if available


def load_model():
    with open(os.path.join(HERE, 'model.json')) as f:
        return json.load(f)


def raw_columns():
    path = os.path.join(HERE, 'patients.csv')
    if os.path.exists(path):
        return list(pd.read_csv(path, nrows=0).columns)
    return None


def predict_frame(new):
    m = load_model()
    cols = raw_columns()
    if cols is not None:
        new = new.reindex(columns=cols)
    for c in ['arrival_date', 'palliative_team_date', 'feeding_tube_date',
              'left_date', 'death_date', 'last_news_date']:
        if c in new.columns:
            new[c] = pd.to_datetime(new[c], errors='coerce')
    X = make_features(new).reindex(columns=m['feature_columns'])
    med = pd.Series(m['imputer_medians']).reindex(m['feature_columns'])
    Xf = X.fillna(med)
    ind = pd.DataFrame({f'missing:{c}': X[c].isna().astype(float) for c in m['missing_indicator_columns']},
                       index=X.index)
    Z = pd.concat([Xf, ind], axis=1).values.astype(float)
    Z = (Z - np.array(m['scaler_mean'])) / np.array(m['scaler_scale'])
    logit = Z @ np.array(m['coef']) + m['intercept']
    p = 1.0 / (1.0 + np.exp(-np.clip(logit, -700, 700)))
    return np.clip(p, 0.0, 1.0)


def main():
    if len(sys.argv) != 3:
        sys.exit('usage: python3 predict.py new_patients.csv out.csv')
    new = pd.read_csv(sys.argv[1])
    p = predict_frame(new)
    pd.DataFrame({'p_alive_6m': np.round(p, 6)}).to_csv(sys.argv[2], index=False)


if __name__ == '__main__':
    main()
