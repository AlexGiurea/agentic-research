"""Usage: python3 predict.py new_patients.csv out.csv"""
import glob, os, sys
import numpy as np, pandas as pd, lightgbm as lgb
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import make_features


def main(src, dst):
    d = pd.read_csv(src)
    p = np.zeros(0)
    if len(d):
        X = make_features(d)
        files = sorted(glob.glob(os.path.join(HERE, 'model', 'model_*.txt')))
        p = np.mean([lgb.Booster(model_file=f).predict(X, num_threads=1) for f in files], axis=0)
    pd.DataFrame({'p_alive_6m': np.clip(p, 0, 1)}).to_csv(dst, index=False)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
