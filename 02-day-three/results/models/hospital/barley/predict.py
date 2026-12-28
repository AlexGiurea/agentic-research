"""Usage: python3 predict.py new_patients.csv out.csv"""
import os, sys, warnings
os.environ["OMP_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")
import joblib, pandas as pd

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
from features import build

def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    raw = pd.read_csv(sys.argv[1])
    model = joblib.load(os.path.join(here, "model.joblib"))
    p = model.predict_proba(build(raw))[:, 1] if len(raw) else []
    pd.DataFrame({"p_alive_6m": p}).to_csv(sys.argv[2], index=False)

if __name__ == "__main__":
    main()
