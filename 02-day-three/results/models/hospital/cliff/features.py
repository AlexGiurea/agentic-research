"""Shared feature/label code. Uses only information available at day 3
(day 1 = arrival date, day 3 = arrival + 2 days)."""
import numpy as np
import pandas as pd

HORIZON_DAYS = 182          # six months, counted from day 3
DAY3_OFFSET = 2             # day 3 = arrival_date + 2 days

CAT_COLS = {
    'arrival': ['emergency', 'other hospital', 'planned'],
    'main_problem': ['advanced cancer', 'heart failure', 'kidney failure', 'liver failure',
                     'major bleeding', 'pneumonia', 'sepsis', 'stroke'],
    'lives': ['alone', 'care home', 'with others'],
    'oxygen_d3': ['none', 'mask', 'nasal tube', 'high flow'],
}
NUM_COLS = ['age', 'long_term_conditions', 'home_medicines', 'earlier_stay_days',
            'pulse_d1', 'pulse_d3', 'breaths_d1', 'breaths_d3', 'upper_pressure_d3',
            'fever_days_d1_d3', 'lactate_d3', 'egfr_d3', 'albumin_d3', 'haemoglobin_d3',
            'crp_d3', 'troponin_d1', 'falls_last_year', 'weight_kg', 'nutrition_score']


def load_raw(path):
    df = pd.read_csv(path)
    for c in ['arrival_date', 'palliative_team_date', 'feeding_tube_date',
              'left_date', 'death_date', 'last_news_date']:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors='coerce')
    return df


def make_features(df):
    """Build the day-3 feature table. Works on rows with any cell empty."""
    X = pd.DataFrame(index=df.index)
    for c in NUM_COLS:
        X[c] = pd.to_numeric(df[c], errors='coerce')
    X['sex_male'] = (df['sex'].astype(str).str.upper().str.strip() == 'M').astype(float)
    X.loc[df['sex'].isna(), 'sex_male'] = np.nan
    X['walks_unaided'] = df['walks_unaided'].map({'yes': 1.0, 'no': 0.0})
    X['confused_d3'] = df['confused_d3'].map({'yes': 1.0, 'no': 0.0})
    for c, levels in CAT_COLS.items():
        for lv in levels:
            X[f'{c}={lv}'] = (df[c] == lv).astype(float).where(df[c].notna(), np.nan)
    # Date-based flags, counted only if they happened by day 3.
    arr = df['arrival_date']
    cutoff = arr + pd.Timedelta(days=DAY3_OFFSET)
    if 'palliative_team_date' in df.columns:
        pt = df['palliative_team_date']
        X['palliative_by_d3'] = ((pt <= cutoff) & pt.notna()).astype(float)
    if 'feeding_tube_date' in df.columns:
        ft = df['feeding_tube_date']
        X['feeding_tube_by_d3'] = ((ft <= cutoff) & ft.notna()).astype(float)
    # Simple derived trends between day 1 and day 3.
    X['pulse_change'] = X['pulse_d3'] - X['pulse_d1']
    X['breaths_change'] = X['breaths_d3'] - X['breaths_d1']
    X['shock_index_d3'] = X['pulse_d3'] / X['upper_pressure_d3'].where(X['upper_pressure_d3'] > 0)
    X['age_ge80'] = (X['age'] >= 80).astype(float)
    return X


def make_label(df):
    """1 = alive 182 days after day 3, 0 = died within that window.
    Returns (y, usable_mask). Rows that died or were lost before day 3 are not usable."""
    arr = df['arrival_date']
    day3 = arr + pd.Timedelta(days=DAY3_OFFSET)
    death = df['death_date']
    end = day3 + pd.Timedelta(days=HORIZON_DAYS)
    died_in_window = death.notna() & (death <= end)
    y = (~died_in_window).astype(int)
    alive_day3 = ~(death.notna() & (death < day3))
    # Everyone alive without a death date has follow-up beyond the window.
    followed = death.notna() | (df['last_news_date'] >= end)
    usable = alive_day3 & followed
    return y, usable
