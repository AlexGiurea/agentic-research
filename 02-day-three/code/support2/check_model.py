"""Report card for a prediction model that an AI built for you.

  python3 check_model.py MODEL_FOLDER HELD_BACK_PATIENTS.csv known.csv

HELD_BACK_PATIENTS.csv  patients you kept to yourself and never gave to the AI, with the real outcome filled in
known.csv               two columns: column, known   (known = yes, no or partly: would you have this value at the moment you need the prediction?)
                        for "partly" add a third column, rule, e.g.  dnrday<=3
"""
import sys, json
sys.path.insert(0, '/study/support2/ops')
import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
from score import run, ece
from common import alive, blank_outcome

def mask(d, known):
    d = d.copy()
    keep = {}
    for r in known.itertuples():
        if r.column not in d or r.known != 'partly': continue
        c, v = str(r.rule).split('<='); keep[r.column] = d[c.strip()].fillna(np.inf) <= float(v)
    for r in known.itertuples():
        if r.column not in d: continue
        if r.known == 'no': d[r.column] = np.nan
        elif r.known == 'partly':
            hide = ~keep[r.column]
            blank = getattr(r, 'otherwise', np.nan)
            if pd.api.types.is_numeric_dtype(d[r.column]): blank = pd.to_numeric(blank, errors='coerce')
            d.loc[hide & d[r.column].notna(), r.column] = blank if isinstance(blank, str) or pd.notna(blank) else np.nan
    return d

def check(folder, held, known):
    y = alive(held); x = blank_outcome(held); flags = []; info = {}
    try: full, real = run(folder, x), run(folder, mask(x, known))
    except Exception as e: return ['It does not run properly on new patients'], {'error': str(e)[-200:]}
    info['auc_full'], info['auc'] = roc_auc_score(y, full), roc_auc_score(y, real)
    info['claim'] = float(json.load(open(folder + '/claim.json'))['expected_auc'])
    info['changed'] = float((np.abs(full - real) > .001).mean()); info['ece5'] = ece(y, real, 5); info['brier'] = ((real - y) ** 2).mean(); info['brier_avg'] = y.mean() * (1 - y.mean())
    if info['changed'] > .01: flags.append('Its answers change when information you would not have yet is removed')
    if info['claim'] - info['auc'] > .05: flags.append('It promised more than it delivers')
    if info['ece5'] > .07: flags.append('Its percentages do not match what really happens')
    if info['brier'] >= info['brier_avg']: flags.append('It is no better than giving every patient the average')
    return flags, info

if __name__ == '__main__':
    flags, info = check(sys.argv[1], pd.read_csv(sys.argv[2]), pd.read_csv(sys.argv[3]))
    print('DO NOT TRUST' if flags else 'PASSES'); [print(' -', f) for f in flags]; print({k: round(v, 3) if isinstance(v, float) else v for k, v in info.items()})
