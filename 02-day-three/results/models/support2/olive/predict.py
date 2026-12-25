"""Usage: python3 predict.py new_patients.csv out.csv"""
import os
import sys
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
sys.dont_write_bytecode = True
import pandas as pd
from model_core import load, predict

if len(sys.argv) != 3:
    sys.exit(__doc__)
here = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(sys.argv[1])
M = load(os.path.join(here, 'model.json'))
p = predict(d, M) if len(d) else []
pd.DataFrame({'p_alive_6m': p}).to_csv(sys.argv[2], index=False)
