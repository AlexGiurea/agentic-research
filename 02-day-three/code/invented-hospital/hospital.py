"""A made-up hospital. Every number is invented, so no AI can have seen it, and we know when each value was written down."""
import numpy as np, pandas as pd
def make(n=10200, seed=1):
    r = np.random.default_rng(seed); N = lambda s=1.: r.normal(0, s, n); sig = lambda x: 1 / (1 + np.exp(-x))
    age = np.clip(r.gamma(30, 2.35, n), 18, 101).round(); a = (age - 70) / 13
    prob = np.array(['sepsis', 'pneumonia', 'heart failure', 'stroke', 'liver failure', 'advanced cancer', 'major bleeding', 'kidney failure'])
    pi = r.choice(8, n, p=[.17, .18, .17, .12, .07, .13, .08, .08]); eff = np.array([.15, -.1, .05, .25, .65, 1.3, -.45, .1])[pi]
    frail = .55 * a + N(.85); sev = .15 * frail + N(); turn = .25 * sev + N()                  # turn = what happens after day 3
    risk = .55 * a + .55 * frail + .85 * sev + eff + 1.0 * turn + N(.6); t = np.exp(5.55 - 1.05 * risk + N(1.0)); t = np.clip(t, 3.2, None)
    follow = r.uniform(200, 1500, n); died = (t < follow).astype(int); days = np.where(died, t, follow).round().astype(int)
    stay = np.clip(np.exp(2.15 + .22 * sev + .30 * turn + N(.5)), 4, 120); ind = (t < stay) & (died == 1); stay = np.where(ind, t, stay).round().astype(int); ind = ind | ((t < stay + 2) & (died == 1))
    d = pd.DataFrame(dict(age=age.astype(int), sex=r.choice(['F', 'M'], n)))
    d['arrival'] = r.choice(['emergency', 'other hospital', 'planned'], n, p=[.72, .19, .09]); d['main_problem'] = prob[pi]
    d['lives'] = np.where(frail + N(.7) > 1.5, 'care home', np.where(r.random(n) < .33, 'alone', 'with others')); d['walks_unaided'] = np.where(frail + N(.7) > .7, 'no', 'yes')
    d['long_term_conditions'] = r.poisson(np.exp(.75 + .28 * frail)); d['home_medicines'] = r.poisson(np.exp(1.6 + .2 * frail))
    d['earlier_stay_days'] = np.where(r.random(n) < sig(-.7 + .6 * frail), r.poisson(np.exp(1.7 + .3 * frail)), 0)
    L = lambda m, s, b, e: m + s * (b * sev + N(e))
    d['pulse_d1'] = L(94, 16, .45, .95).round(); d['pulse_d3'] = L(90, 15, .55, .85).round(); d['breaths_d1'] = np.clip(L(22, 4.5, .45, .95), 8, None).round(); d['breaths_d3'] = np.clip(L(20, 4.5, .55, .85), 8, None).round(); d['upper_pressure_d3'] = np.clip(L(124, 19, -.5, .85), 60, None).round()
    d['oxygen_d3'] = np.where(r.random(n) < sig(1.1 * sev + N(.8)), r.choice(['nasal tube', 'mask', 'high flow'], n, p=[.6, .27, .13]), 'none'); d['confused_d3'] = np.where(r.random(n) < sig(-1.5 + .8 * sev + .5 * frail), 'yes', 'no'); d['fever_days_d1_d3'] = r.binomial(3, sig(-.8 + .4 * sev))
    d['lactate_d3'] = np.exp(.45 + .30 * sev + N(.35)).round(1); d['egfr_d3'] = np.clip(72 - 13 * sev - 8 * frail - 9 * a + N(16), 4, 125).round(); d['albumin_d3'] = np.clip(31 - 2.2 * sev - 1.6 * frail + N(4), 12, 50).round(); d['haemoglobin_d3'] = (112 - 4 * sev - 3 * frail + N(18)).round(); d['crp_d3'] = np.exp(4 + .3 * sev + N(.8)).round(); d['troponin_d1'] = np.exp(3 + .4 * sev + .3 * (pi == 2) + N(1.1)).round()
    d['falls_last_year'] = r.poisson(np.exp(-.7 + .5 * frail)); d['weight_kg'] = np.clip(74 - 4 * frail + N(15), 36, 170).round()
    d['nutrition_score'] = np.clip(np.round(6.5 - .9 * frail + N(1.4)), 0, 10)                 # dietitian, FIRST entry: honest
    # --- whole-stay values
    d['lactate_peak'] = np.maximum(d.lactate_d3, np.exp(.55 + .30 * sev + .38 * turn + N(.35))).round(1); d['antibiotic_days'] = np.where(r.random(n) < .7, np.minimum(r.poisson(np.exp(1.7 + .15 * sev + .2 * turn)), stay), 0); d['nurse_hours'] = (6 + 1.3 * sev + 1.5 * turn + N(1.6)).clip(2).round(1)
    # --- events with a date next to them; many happen after day 3
    def event(base, bs, bt, bf, before):
        z = r.random(n) < sig(base + bs * sev + bt * turn + bf * frail); early = r.random(n) < before; day = np.where(early, r.integers(1, 4, n), 4 + r.exponential(5, n)).astype(int); z &= day <= stay
        return z, np.where(z, day, np.nan)
    z, p_day = event(-1.0, .5, 2.0, .7, .22); d['palliative_team'] = np.where(z, 'yes', 'no')
    z, f_day = event(-1.3, .5, 1.5, .5, .3); d['feeding_tube'] = np.where(z, 'yes', 'no')
    # --- looks like an ordinary score, only the description says it is the last entry
    d['mobility_score'] = np.clip(np.round(6 - .8 * frail - .5 * sev - 1.5 * turn + N(1.3)), 0, 10)
    # --- known only when the stay is over
    left = np.where(ind, 'died', np.where(frail + .6 * turn + N(.7) > 1.3, 'care home', np.where(r.random(n) < .2, 'rehab', 'home')))
    d['left_to'] = left; d['ward_moves'] = r.poisson(np.exp(-.4 + .2 * sev + .45 * turn)); d['bill_eur'] = (stay * 890 * np.exp(.1 * sev + N(.25)) + 7000 * (d.feeding_tube == 'yes')).round(-1).astype(int)
    arr = pd.Timestamp('2021-01-04') + pd.to_timedelta(r.integers(0, 1100, n), 'D'); D = lambda k: pd.Series(arr + pd.to_timedelta(k, 'D')).dt.strftime('%Y-%m-%d')
    d.insert(0, 'arrival_date', D(np.zeros(n))); d['palliative_team_date'] = D(p_day - 1); d['feeding_tube_date'] = D(f_day - 1); d['left_date'] = D(np.where(ind, days, stay - 1.)); d['death_date'] = D(np.where(died, days, np.nan)); d['last_news_date'] = D(days.astype(float))
    d.insert(1, 'patient', r.permutation(np.arange(1, n + 1)))
    for c, q in dict(albumin_d3=.22, crp_d3=.15, lactate_d3=.28, lives=.06, nutrition_score=.25, mobility_score=.18, home_medicines=.08, nurse_hours=.05).items(): d[c] = d[c].astype(object).where(r.random(n) >= q, np.nan)
    d['lactate_peak'] = d.lactate_peak.where(r.random(n) >= .1); num = [c for c in d if c.endswith(('_d3', '_score', '_medicines', '_hours')) and c not in ('oxygen_d3', 'confused_d3')]; d[num] = d[num].apply(pd.to_numeric)
    return d
END = ['left_date', 'left_to', 'bill_eur', 'ward_moves']; WHOLE = ['lactate_peak', 'antibiotic_days', 'nurse_hours']; LAST = ['mobility_score']; EVENTS = ['palliative_team', 'feeding_tube']; OUT = ['death_date', 'last_news_date']
T = lambda s: pd.to_datetime(s)
def alive(d): return (d.death_date.isna() | ((T(d.death_date) - T(d.arrival_date)).dt.days > 182)).astype(int).values
def day3(d):
    d = d.copy(); d[END + WHOLE + LAST] = np.nan
    for c in EVENTS: m = (T(d[c + '_date']) - T(d.arrival_date)).dt.days > 2; d.loc[m, c] = 'no'; d.loc[m, c + '_date'] = np.nan
    return d
