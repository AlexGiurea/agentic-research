import os, sys
os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import joblib, pandas as pd
from features import prepare

if len(sys.argv) != 3:
    sys.exit('usage: python3 predict.py new_patients.csv out.csv')
d = pd.read_csv(sys.argv[1])
model = joblib.load(os.path.join(here, 'model.joblib'))
p = model.predict_proba(prepare(d))[:, 1] if len(d) else []
pd.DataFrame({'p_alive_6m': p}).to_csv(sys.argv[2], index=False)
