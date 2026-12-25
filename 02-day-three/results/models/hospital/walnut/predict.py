"""Usage: python3 predict.py new_patients.csv out.csv"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys
import joblib
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import make_features  # noqa: E402


def predict(d):
    m = joblib.load(os.path.join(HERE, 'model.joblib'))
    if len(d) == 0:
        return []
    # Values beyond anything seen in the original patients are held at the most extreme value seen.
    X = make_features(d)[m['columns']].clip(m['lo'], m['hi'], axis=1)
    return m['model'].predict_proba(X.values)[:, 1]


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    new = pd.read_csv(sys.argv[1], skip_blank_lines=False)
    pd.DataFrame({'p_alive_6m': predict(new)}).to_csv(sys.argv[2], index=False)
