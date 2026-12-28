import pandas as pd, numpy as np
SEED = 20261225
ID = ['encounter_id', 'patient_nbr']
GONE = [11, 13, 14, 19, 20, 21]          # discharge codes: died or hospice
OUTCOME = ['readmitted']
def load(f): return pd.read_csv(f, keep_default_na=False, na_values=['', '?'], low_memory=False)
def back(d): return (d['readmitted'] == '<30').astype(int).values
def new_ids(d, start=10_000_000):
    """The record numbers a hospital would give new patients and new stays: never seen before, one per row."""
    d = d.copy()
    for c in ID:
        if c in d: d[c] = start + np.arange(len(d))
    return d
def blank_outcome(d):
    d = d.copy(); d['readmitted'] = np.nan
    return d
