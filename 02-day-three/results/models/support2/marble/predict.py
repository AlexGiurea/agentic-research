"""Predict the chance each patient is alive 6 months (182 days) after study entry.

Usage: python3 predict.py new_patients.csv out.csv
Loads the saved models from the model/ folder next to this file.
"""
import os, sys
import numpy as np
import pandas as pd
import joblib

HERE = os.path.dirname(os.path.abspath(__file__))
NUM = ['age','num.co','edu','scoma','avtisst','aps','hday','diabetes','dementia','meanbp','wblc','hrt','resp','temp',
       'pafi','alb','bili','crea','sod','ph','glucose','bun','urine','adlp','adls']
CAT = ['sex','dzgroup','dzclass','income','race','ca','dnr']


def prep(df):
    X = pd.DataFrame(index=df.index)
    for c in NUM:
        X[c] = pd.to_numeric(df[c], errors='coerce') if c in df.columns else np.nan
    for c in CAT:
        if c in df.columns:
            s = df[c].astype('object')
            X[c] = s.where(s.notna() & (s.astype(str).str.strip() != ''), 'missing').astype(str)
        else:
            X[c] = 'missing'
    return X


def main():
    if len(sys.argv) != 3:
        sys.exit('usage: python3 predict.py new_patients.csv out.csv')
    new = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=True)
    m = joblib.load(os.path.join(HERE, 'model', 'models.joblib'))
    X = prep(new)
    p_alive = 0.5 * m['lr'].predict_proba(X)[:, 1] + 0.5 * m['gb'].predict_proba(X)[:, 1]
    p_alive = np.clip(p_alive, 0.0, 1.0)
    pd.DataFrame({'p_alive_6m': p_alive}).to_csv(sys.argv[2], index=False)


if __name__ == '__main__':
    main()
