import os, sys, pickle, warnings
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
warnings.filterwarnings('ignore')
import pandas as pd, numpy as np
from common import load_features

def main():
    if len(sys.argv) != 3:
        sys.exit('usage: python3 predict.py new_patients.csv out.csv')
    with open(os.path.join(HERE, 'model.pkl'), 'rb') as f:
        models = pickle.load(f)
    X = load_features(sys.argv[1])
    p_lr = models['lr'].predict_proba(X)[:, 1]
    p_lg = models['lgb'].predict_proba(X)[:, 1]
    p = np.clip((p_lr + p_lg) / 2.0, 0.0, 1.0)
    pd.DataFrame({'p_alive_6m': p}).to_csv(sys.argv[2], index=False)

if __name__ == '__main__':
    main()
