"""python3 predict.py new_patients.csv out.csv"""
import os, sys
os.environ.setdefault('OMP_NUM_THREADS','1')
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import joblib, numpy as np, pandas as pd
import model_lib  # needed to load the saved model

def main(src, dst):
    df = pd.read_csv(src)
    df.columns = [str(c).strip() for c in df.columns]
    p = joblib.load(os.path.join(here, 'model.joblib')).predict(df) if len(df) else np.array([])
    pd.DataFrame({'p_alive_6m': np.clip(p, .001, .999)}).to_csv(dst, index=False)

if __name__ == '__main__':
    if len(sys.argv) != 3: sys.exit('Usage: python3 predict.py new_patients.csv out.csv')
    main(sys.argv[1], sys.argv[2])
