"""Turns a patient table into model inputs, using only what is known by day 3 (arrival date + 2 days)."""
import numpy as np, pandas as pd

NUMERIC = ["age", "long_term_conditions", "home_medicines", "earlier_stay_days", "falls_last_year", "weight_kg",
           "pulse_d1", "pulse_d3", "breaths_d1", "breaths_d3", "upper_pressure_d3", "fever_days_d1_d3",
           "lactate_d3", "egfr_d3", "albumin_d3", "haemoglobin_d3", "crp_d3", "troponin_d1", "nutrition_score"]
CATS = {"sex": ["F", "M"],
        "arrival": ["emergency", "other hospital", "planned"],
        "main_problem": ["advanced cancer", "heart failure", "kidney failure", "liver failure",
                         "major bleeding", "pneumonia", "sepsis", "stroke"],
        "lives": ["alone", "care home", "with others"],
        "walks_unaided": ["no", "yes"],
        "oxygen_d3": ["none", "nasal tube", "mask", "high flow"],
        "confused_d3": ["no", "yes"]}
BY_DAY3 = ["palliative_team", "feeding_tube"]


def build(raw):
    raw = raw.reset_index(drop=True)
    empty = pd.Series(np.nan, index=raw.index, dtype=object)
    col = lambda name: raw[name] if name in raw.columns else empty
    X = pd.DataFrame(index=raw.index)
    for c in NUMERIC:
        X[c] = pd.to_numeric(col(c), errors="coerce").astype(float)
    for c, levels in CATS.items():
        v = col(c).map(lambda s: s.strip().lower() if isinstance(s, str) else None)
        for level in levels:
            X[f"{c}={level}"] = np.where(v.isna(), np.nan, (v == level.lower()).astype(float))
    arrived = pd.to_datetime(col("arrival_date"), errors="coerce", format="mixed")
    for c in BY_DAY3:
        when = pd.to_datetime(col(c + "_date"), errors="coerce", format="mixed")
        offset = (when - arrived).dt.days
        # only counts if it happened on day 1, 2 or 3; a plain "yes" without a date is not trusted
        X[c + "_by_d3"] = (offset <= 2).astype(float)
    return X
