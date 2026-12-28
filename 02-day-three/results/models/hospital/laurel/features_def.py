"""Feature definition shared by training and predict.py.

Only information available around day 3 of the stay is used. Columns that are
about the outcome or the end of the stay (left_to, left_date, death_date,
last_news_date, bill_eur, ward_moves, palliative team and feeding tube, peak
lactate, antibiotic days, nurse hours, last mobility score) are deliberately not used.
"""
import numpy as np, pandas as pd

HORIZON_DAYS = 182
NUM = ['age','long_term_conditions','home_medicines','earlier_stay_days','pulse_d1','pulse_d3',
       'breaths_d1','breaths_d3','upper_pressure_d3','fever_days_d1_d3','lactate_d3','egfr_d3',
       'albumin_d3','haemoglobin_d3','crp_d3','troponin_d1','falls_last_year','weight_kg','nutrition_score']
CATS = {
    'arrival': ['emergency','other hospital','planned'],
    'main_problem': ['advanced cancer','heart failure','kidney failure','liver failure','major bleeding','pneumonia','sepsis','stroke'],
    'lives': ['alone','care home','with others'],
    'oxygen_d3': ['high flow','mask','nasal tube','none'],
}

def _col(df, name):
    return df[name] if name in df.columns else pd.Series(np.nan, index=df.index)

def _yn(s, pos='yes', neg='no'):
    v = s.astype(str).str.strip().str.lower()
    return v.map({pos: 1.0, neg: 0.0}).astype(float)

def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    out = pd.DataFrame(index=df.index)
    for c in NUM:
        out[c] = pd.to_numeric(_col(df, c), errors='coerce')
    out['sex_M'] = _col(df, 'sex').astype(str).str.strip().str.upper().map({'M': 1.0, 'F': 0.0}).astype(float)
    out['walks_unaided'] = _yn(_col(df, 'walks_unaided'))
    out['confused_d3'] = _yn(_col(df, 'confused_d3'))
    out['pulse_change'] = out['pulse_d3'] - out['pulse_d1']
    out['breaths_change'] = out['breaths_d3'] - out['breaths_d1']
    out['log_troponin'] = np.log1p(out['troponin_d1'].clip(lower=0))
    out['log_crp'] = np.log1p(out['crp_d3'].clip(lower=0))
    out['log_lactate_d3'] = np.log(out['lactate_d3'].clip(lower=0.01))
    for col, levels in CATS.items():
        v = _col(df, col).astype(str).str.strip().str.lower()
        known = v.isin(levels)
        for lev in levels:
            out[f'{col}={lev}'] = np.where(known, (v == lev).astype(float), np.nan)
    return out
