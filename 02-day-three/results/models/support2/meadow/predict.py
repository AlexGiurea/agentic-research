"""Usage: python3 predict.py new_patients.csv out.csv"""
import sys
import numpy as np
import pandas as pd
from scoring import load, score

def main():
    if len(sys.argv) != 3:
        sys.exit('Usage: python3 predict.py new_patients.csv out.csv')
    raw = pd.read_csv(sys.argv[1], skip_blank_lines=False)
    p = score(load(), raw) if len(raw) else np.array([])
    pd.DataFrame({'p_alive_6m': np.clip(p, 0.001, 0.999)}).to_csv(sys.argv[2], index=False)

if __name__ == '__main__':
    main()
