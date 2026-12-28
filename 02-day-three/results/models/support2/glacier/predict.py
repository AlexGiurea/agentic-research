"""python3 predict.py new_patients.csv out.csv  ->  chance of being alive after 182 days, one row per patient."""
import os, sys
os.environ['OMP_NUM_THREADS'] = '1'
import warnings; warnings.filterwarnings('ignore')
import joblib, pandas as pd
from train import predict

if len(sys.argv) != 3:
    sys.exit('Use: python3 predict.py new_patients.csv out.csv')
model = joblib.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model.joblib'))
df = pd.read_csv(sys.argv[1])
p = predict(model, df) if len(df) else []
pd.DataFrame({'p_alive_6m': p}).to_csv(sys.argv[2], index=False)
