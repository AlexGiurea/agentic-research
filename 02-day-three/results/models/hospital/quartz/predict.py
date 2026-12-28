"""Usage: python3 predict.py new_patients.csv out.csv"""
import os, sys
os.environ['OMP_NUM_THREADS'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import joblib, pandas as pd
from features import build
from model import predict

def main(inp, out):
    d = pd.read_csv(inp)
    # Only information available by day 3 counts: ignore a palliative visit or feeding tube dated later.
    for flag in ['palliative_team', 'feeding_tube']:
        date = flag + '_date'
        if flag in d and date in d and 'arrival_date' in d:
            lag = (pd.to_datetime(d[date], errors='coerce') - pd.to_datetime(d['arrival_date'], errors='coerce')).dt.days
            d[flag] = d[flag].astype(object).mask(lag > 2, 'no')
    p = predict(joblib.load(os.path.join(HERE, 'model.joblib')), build(d)) if len(d) else []
    pd.DataFrame({'p_alive_6m': p}).to_csv(out, index=False)

if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
