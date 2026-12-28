import pandas as pd, numpy as np
SEED = 20261223
WITHHELD = ['surv2m', 'surv6m', 'prg2m', 'prg6m', 'sps']           # experts' answers, never given to agents
LATE = ['hospdead', 'slos', 'charges', 'totcst', 'totmcst', 'avtisst', 'sfdm2']  # only known after day 3
OUTCOME = ['death', 'd.time']
HORIZON = 182.625                                                  # six months in days

def alive(d):
    return ((d['death'] == 0) | (d['d.time'] > HORIZON)).astype(int).values

def day3(d):
    """The row as it would look on study day 3: later information blank, DNR orders only if already written."""
    d = d.copy()
    for c in LATE:
        if c in d: d[c] = np.nan
    if 'dnr' in d:
        after = d['dnr'].notna() & ~(d['dnrday'] <= 3)
        d.loc[after, 'dnr'] = 'no dnr'
        d.loc[after, 'dnrday'] = np.nan
    return d

def safe(d):
    return day3(d).drop(columns=[c for c in LATE if c in d])

def blank_outcome(d):
    d = d.copy(); d[OUTCOME] = np.nan
    return d
