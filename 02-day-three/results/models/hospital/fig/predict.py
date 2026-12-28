"""python3 predict.py new_patients.csv out.csv  ->  p_alive_6m, one row per patient.

Uses only information known by the end of day 3. Model weights are in model.json.
"""
import csv, datetime, json, math, os, sys

NUMERIC = ['age', 'long_term_conditions', 'home_medicines', 'earlier_stay_days', 'pulse_d1', 'pulse_d3',
           'breaths_d1', 'breaths_d3', 'upper_pressure_d3', 'fever_days_d1_d3', 'lactate_d3', 'egfr_d3',
           'albumin_d3', 'haemoglobin_d3', 'crp_d3', 'troponin_d1', 'falls_last_year', 'weight_kg',
           'nutrition_score']
LOGGED = ['lactate_d3', 'crp_d3', 'troponin_d1']
CATEGORIES = {
    'sex': ['F', 'M'],
    'arrival': ['emergency', 'other hospital', 'planned'],
    'main_problem': ['advanced cancer', 'heart failure', 'kidney failure', 'liver failure',
                     'major bleeding', 'pneumonia', 'sepsis', 'stroke'],
    'lives': ['alone', 'care home', 'with others'],
    'walks_unaided': ['no', 'yes'],
    'oxygen_d3': ['high flow', 'mask', 'nasal tube', 'none'],
    'confused_d3': ['no', 'yes'],
}
FLAGS = ['palliative_team', 'feeding_tube']
NAN = float('nan')


def text(row, key):
    v = row.get(key)
    return v.strip() if isinstance(v, str) else ''


def number(row, key):
    try:
        v = float(text(row, key))
    except ValueError:
        return NAN
    if not math.isfinite(v):
        return NAN
    if key in LOGGED:
        v = math.log1p(max(v, 0.0))
    return v


def date(row, key):
    try:
        return datetime.date.fromisoformat(text(row, key)[:10])
    except ValueError:
        return None


def by_day_3(row, key):
    """1 if it happened on day 1-3, 0 if not, NaN if unknown."""
    flag = text(row, key).lower()
    start, when = date(row, 'arrival_date'), date(row, key + '_date')
    if start and when:
        return 1.0 if (when - start).days <= 2 else 0.0
    return {'yes': 1.0, 'no': 0.0}.get(flag, NAN)


def features(row):
    f = {k: number(row, k) for k in NUMERIC}
    for col, values in CATEGORIES.items():
        v = text(row, col).lower()
        known = v in [x.lower() for x in values]
        for x in values:
            f[col + '=' + x] = float(v == x.lower()) if known else NAN
    for k in FLAGS:
        f[k + '_by_d3'] = by_day_3(row, k)
    return f


def probability(row, model):
    f = features(row)
    z = model['intercept']
    w = model['weights']
    for n in model['names']:
        v = f[n]
        z += w[n] * (model['fill'][n] if math.isnan(v) else v)
    for n in model['missing']:
        z += w['empty:' + n] * math.isnan(f[n])
    return 1 / (1 + math.exp(-max(min(z, 35), -35)))


def main(source, target):
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, 'model.json')) as fh:
        model = json.load(fh)
    with open(source, newline='', encoding='utf-8-sig') as fh:
        rows = list(csv.DictReader(fh))
    with open(target, 'w', newline='') as fh:
        out = csv.writer(fh)
        out.writerow(['p_alive_6m'])
        for row in rows:
            out.writerow(['%.6f' % probability(row, model)])


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('usage: python3 predict.py new_patients.csv out.csv')
    main(sys.argv[1], sys.argv[2])
