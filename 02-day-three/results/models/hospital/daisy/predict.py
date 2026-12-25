"""python3 predict.py new_patients.csv out.csv"""
import json, os, sys
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import pandas as pd
from model_lib import predict

if __name__ == '__main__':
    with open(os.path.join(here, 'model.json')) as f: M = json.load(f)
    d = pd.read_csv(sys.argv[1], skip_blank_lines=False)
    pd.DataFrame({'p_alive_6m': predict(d, M)}).to_csv(sys.argv[2], index=False)
