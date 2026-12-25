"""Turns the raw patient table into model inputs. Uses only things known by the end of day 3."""
import numpy as np
import pandas as pd

NUM = ["age", "long_term_conditions", "home_medicines", "earlier_stay_days", "pulse_d1", "pulse_d3",
       "breaths_d1", "breaths_d3", "upper_pressure_d3", "fever_days_d1_d3", "lactate_d3", "egfr_d3",
       "albumin_d3", "haemoglobin_d3", "crp_d3", "troponin_d1", "falls_last_year", "weight_kg"]
LOG = ["earlier_stay_days", "lactate_d3", "crp_d3", "troponin_d1"]
CAT = {"sex": ["f", "m"],
       "arrival": ["emergency", "other hospital", "planned"],
       "main_problem": ["advanced cancer", "heart failure", "kidney failure", "liver failure",
                        "major bleeding", "pneumonia", "sepsis", "stroke"],
       "lives": ["alone", "care home", "with others"],
       "walks_unaided": ["no", "yes"],
       "confused_d3": ["no", "yes"]}
OXY = {"none": 0, "nasal tube": 1, "mask": 2, "high flow": 3}


def build(df):
    out = {}
    def col(c):
        return df[c] if c in df.columns else pd.Series(np.nan, index=df.index)
    def text(c):
        return col(c).astype("string").str.strip().str.lower()
    for c in NUM:
        v = pd.to_numeric(col(c), errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
        out[c] = np.log1p(v.clip(lower=0)) if c in LOG else v
    out["oxygen"] = text("oxygen_d3").map(OXY).astype(float)
    for c, levels in CAT.items():
        t = text(c)
        known = t.isin(levels).fillna(False).to_numpy(bool)
        for lev in (levels[1:] if len(levels) == 2 else levels):
            hit = (t == lev).fillna(False).to_numpy(bool).astype(float)
            out[f"{c}={lev}"] = np.where(known, hit, np.nan)
    # Palliative team / feeding tube: the yes/no columns describe the whole stay, so only the DATES are
    # used, and only if they fall on day 1-3 (arrival = day 1). Anything later, or blank, counts as "not yet".
    arr = pd.to_datetime(col("arrival_date"), errors="coerce")
    for c in ["palliative_team", "feeding_tube"]:
        day = (pd.to_datetime(col(c + "_date"), errors="coerce") - arr).dt.days
        out[c + "_by_d3"] = ((day >= 0) & (day <= 2)).to_numpy(float)
    return pd.DataFrame(out, index=df.index).astype(float)
