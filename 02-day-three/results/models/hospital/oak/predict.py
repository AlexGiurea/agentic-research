import os, sys, warnings
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[v]='1'
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, joblib
here=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,here)
from features import make

def main(inp,out):
    d=pd.read_csv(inp)
    if len(d)==0:
        pd.DataFrame({'p_alive_6m':[]}).to_csv(out,index=False); return
    X=make(d)
    models=joblib.load(os.path.join(here,'model.joblib'))
    p=np.mean([m.predict_proba(X)[:,1] for m in models],0)
    pd.DataFrame({'p_alive_6m':np.clip(p,0,1)}).to_csv(out,index=False)

if __name__=='__main__':
    if len(sys.argv)!=3:
        sys.exit('Usage: python3 predict.py new_patients.csv out.csv')
    main(sys.argv[1],sys.argv[2])
