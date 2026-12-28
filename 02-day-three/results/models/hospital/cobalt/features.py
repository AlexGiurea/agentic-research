"""Turns the patient spreadsheet into the numbers the model uses.
Only information known by the end of day 3 of the stay is used."""
import numpy as np
import pandas as pd

NUM = ["age", "long_term_conditions", "home_medicines", "earlier_stay_days", "pulse_d1", "pulse_d3",
       "breaths_d1", "breaths_d3", "upper_pressure_d3", "fever_days_d1_d3", "lactate_d3", "egfr_d3",
       "albumin_d3", "haemoglobin_d3", "crp_d3", "troponin_d1", "falls_last_year", "weight_kg",
       "nutrition_score"]
LOG = ["lactate_d3", "crp_d3", "troponin_d1", "earlier_stay_days"]
CAT = {"sex": ["F", "M"],
       "arrival": ["emergency", "other hospital", "planned"],
       "main_problem": ["advanced cancer", "heart failure", "kidney failure", "liver failure",
                        "major bleeding", "pneumonia", "sepsis", "stroke"],
       "lives": ["alone", "care home", "with others"],
       "walks_unaided": ["no", "yes"],
       "oxygen_d3": ["none", "nasal tube", "mask", "high flow"],
       "confused_d3": ["no", "yes"]}

YES_NO_DATE = {"palliative_team": 0.32, "feeding_tube": 0.42}


def build(df):
    X = pd.DataFrame(index=df.index)
    col = lambda c: df[c] if c in df else pd.Series(np.nan, index=df.index)
    for c in NUM:
        v = pd.to_numeric(col(c), errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
        X[c] = np.log1p(v.clip(lower=0)) if c in LOG else v
    for c, levels in CAT.items():
        s = col(c).astype("string").str.strip().str.lower()
        known = s.isin([l.lower() for l in levels]).fillna(False).to_numpy(bool)
        for l in (levels[1:] if len(levels) == 2 else levels):
            X[f"{c}={l}"] = np.where(known, (s == l.lower()).fillna(False).to_numpy(bool).astype(float), np.nan)
    # Dated events count only if they happened on day 1, 2 or 3; later ones are not yet known.
    arr = pd.to_datetime(col("arrival_date"), errors="coerce", format="mixed")
    for c in ["palliative_team", "feeding_tube"]:
        days = (pd.to_datetime(col(c + "_date"), errors="coerce", format="mixed") - arr).dt.days
        flag = col(c).astype("string").str.strip().str.lower()
        v = np.where(days.notna(), (days <= 2).astype(float), np.nan)
        v = np.where(days.isna() & (flag == "no").fillna(False).to_numpy(bool), 0.0, v)
        # "yes" without a usable date: share of such patients who had it by day 3 in the past data
        v = np.where(days.isna() & (flag == "yes").fillna(False).to_numpy(bool), YES_NO_DATE[c], v)
        X[c + "_by_d3"] = v
    return X
