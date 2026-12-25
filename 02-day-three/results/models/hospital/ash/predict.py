import json, os, sys
import pandas as pd
from model import features, score

if len(sys.argv) != 3:
    sys.exit('usage: python3 predict.py new_patients.csv out.csv')
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model.json')) as fh:
    m = json.load(fh)
d = pd.read_csv(sys.argv[1], dtype=str, encoding='utf-8-sig')
pd.DataFrame({'p_alive_6m': score(m, features(d))}).to_csv(sys.argv[2], index=False)
