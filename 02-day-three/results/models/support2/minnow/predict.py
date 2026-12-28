#!/usr/bin/env python3
"""python3 predict.py new_patients.csv out.csv"""
import os, sys
os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import joblib, numpy as np, pandas as pd
from model import features

new = pd.read_csv(sys.argv[1], skip_blank_lines=False)
p = np.clip(joblib.load(os.path.join(here, 'model.joblib')).predict(features(new)), 0, 1) if len(new) else []
pd.DataFrame({'p_alive_6m': p}).to_csv(sys.argv[2], index=False)
