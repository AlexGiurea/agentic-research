"""Usage: python3 predict.py new_patients.csv out.csv"""
import os, sys, warnings
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import joblib
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa
from features import make_features


def main(src, dst):
    raw = pd.read_csv(src, dtype=str)
    b = joblib.load(os.path.join(HERE, 'model.joblib'))
    if len(raw):
        X = make_features(raw).clip(b['lo'], b['hi'], axis=1)
        p = b['model'].predict_proba(X)[:, 1]
    else:
        p = []
    pd.DataFrame({'p_alive_6m': p}).to_csv(dst, index=False)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
