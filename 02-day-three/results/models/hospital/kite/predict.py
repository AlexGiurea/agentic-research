import os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import joblib
import pandas as pd
from model import features

def main():
    if len(sys.argv) != 3:
        sys.exit('usage: python3 predict.py new_patients.csv out.csv')
    df = pd.read_csv(sys.argv[1], dtype=str)
    m = joblib.load(os.path.join(here, 'model.joblib'))
    p = m.predict_proba(features(df))[:, 1] if len(df) else []
    pd.DataFrame({'p_alive_6m': p}).to_csv(sys.argv[2], index=False)

if __name__ == '__main__':
    main()
