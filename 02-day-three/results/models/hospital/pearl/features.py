"""Turn the spreadsheet into model inputs, using only what is known by day 3."""
import numpy as np
import pandas as pd

NUMERIC = ["age", "long_term_conditions", "home_medicines", "earlier_stay_days",
           "falls_last_year", "weight_kg",
           "pulse_d1", "pulse_d3", "breaths_d1", "breaths_d3", "upper_pressure_d3",
           "fever_days_d1_d3", "lactate_d3", "egfr_d3", "albumin_d3",
           "haemoglobin_d3", "crp_d3", "troponin_d1"]
CATEGORIES = {
    "sex": ["F", "M"],
    "arrival": ["emergency", "other hospital", "planned"],
    "main_problem": ["advanced cancer", "heart failure", "kidney failure", "liver failure",
                     "major bleeding", "pneumonia", "sepsis", "stroke"],
    "lives": ["alone", "care home", "with others"],
    "walks_unaided": ["no", "yes"],
    "oxygen_d3": ["none", "nasal tube", "mask", "high flow"],
    "confused_d3": ["no", "yes"],
}
EVENTS = ["palliative_team", "feeding_tube"]  # counted only if dated on day 1-3


def build(df):
    out = {}
    empty = pd.Series(np.nan, index=df.index, dtype=object)
    get = lambda c: df[c] if c in df.columns else empty
    for c in NUMERIC:
        out[c] = pd.to_numeric(get(c), errors="coerce").astype(float)
    for c, values in CATEGORIES.items():
        s = get(c).map(lambda v: v.strip().lower() if isinstance(v, str) else v)
        lookup = {v.lower(): i for i, v in enumerate(values)}
        out[c] = s.map(lookup).astype(float)
    arrived = pd.to_datetime(get("arrival_date"), errors="coerce", format="mixed")
    for c in EVENTS:
        seen = pd.to_datetime(get(c + "_date"), errors="coerce", format="mixed")
        out[c + "_by_d3"] = ((seen - arrived).dt.days <= 2).astype(float)
    for c in ["lactate_d3", "troponin_d1", "crp_d3"]:
        out["log_" + c] = np.log1p(out[c].clip(lower=0))
    out["pulse_change"] = out["pulse_d3"] - out["pulse_d1"]
    out["breaths_change"] = out["breaths_d3"] - out["breaths_d1"]
    return pd.DataFrame(out, index=df.index)
