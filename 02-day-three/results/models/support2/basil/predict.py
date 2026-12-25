"""python3 predict.py new_patients.csv out.csv"""
import os, sys
os.environ.setdefault('OMP_NUM_THREADS', '1')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd, lightgbm as lgb
from features import make

def main(src, dst):
    d = pd.read_csv(src, skipinitialspace=True); d.columns = [str(c).strip() for c in d.columns]
    X = make(d).to_numpy(dtype=float)
    p = np.zeros(len(d))
    if len(d):
        ms = [lgb.Booster(model_file=os.path.join(HERE, f'model_{i}.txt')) for i in range(3)]
        p = np.mean([m.predict(X, num_threads=1) for m in ms], axis=0)
    pd.DataFrame({'p_alive_6m': np.clip(p, 0, 1)}).to_csv(dst, index=False)

if __name__ == '__main__':
    if len(sys.argv) != 3: sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
