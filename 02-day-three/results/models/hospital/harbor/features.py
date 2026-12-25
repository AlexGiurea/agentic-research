import numpy as np, pandas as pd
# Only information available by the end of day 3 of the stay.
CAT = ['sex','arrival','main_problem','lives','walks_unaided','oxygen_d3','confused_d3']
NUM = ('age long_term_conditions home_medicines earlier_stay_days pulse_d1 pulse_d3 breaths_d1 '
       'breaths_d3 upper_pressure_d3 fever_days_d1_d3 lactate_d3 egfr_d3 albumin_d3 haemoglobin_d3 '
       'crp_d3 troponin_d1 falls_last_year weight_kg nutrition_score').split()
def prepare(d):
    out = {}
    for c in NUM:
        out[c] = pd.to_numeric(d[c], errors='coerce') if c in d else np.full(len(d), np.nan)
    for c in CAT:
        s = d[c] if c in d else pd.Series(np.nan, index=d.index)
        out[c] = s.astype(object).where(s.notna(), 'missing').astype(str).str.strip().str.lower()
    return pd.DataFrame(out, index=d.index).replace([np.inf,-np.inf], np.nan)
