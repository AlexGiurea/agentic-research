import os, sys
os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, joblib

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
from model import features, early_known

def main(src, dst):
    d = pd.read_csv(src)
    out = np.empty(0)
    if len(d):
        models = joblib.load(os.path.join(here, 'model.joblib'))
        def run(name, early):
            X = features(d, early)
            return np.mean([m.predict_proba(X)[:, 1] for m in models[name]], axis=0)
        # use the team/feeding-tube information only for patients where it is recorded
        out = np.where(early_known(d), run('early', True), run('basic', False))
    pd.DataFrame({'p_alive_6m': np.clip(out, 0, 1)}).to_csv(dst, index=False)

if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('usage: python3 predict.py new_patients.csv out.csv')
    main(sys.argv[1], sys.argv[2])
