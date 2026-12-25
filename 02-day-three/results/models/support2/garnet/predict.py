"""python3 predict.py new_patients.csv out.csv  ->  out.csv with one column, p_alive_6m"""
import json,os,sys
import pandas as pd
here=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,here)
from feats import features, score
def main():
    if len(sys.argv)!=3: sys.exit('Usage: python3 predict.py new_patients.csv out.csv')
    d=pd.read_csv(sys.argv[1],dtype=str,encoding='utf-8-sig')
    d.columns=[c.strip() for c in d.columns]
    with open(os.path.join(here,'model.json')) as f: m=json.load(f)
    p=score(m,features(d))
    pd.DataFrame({'p_alive_6m':p}).to_csv(sys.argv[2],index=False)
    print(f'{len(d)} patients scored -> {sys.argv[2]}')
main()
