"""Report card v3. check(folder, held_back, known). known.csv: column,known,rule,otherwise
rule for "partly":  some_column<=3   or   later_date - earlier_date <= 2   (days). Every held-back patient first gets a new number."""
from score3 import *
def keep(d, rule):
    a, v = str(rule).split('<='); v = float(v)
    if ' - ' in a: x, y = [c.strip() for c in a.split(' - ')]; return (pd.to_datetime(d[x]) - pd.to_datetime(d[y])).dt.days.fillna(np.inf) <= v
    return pd.to_numeric(d[a.strip()], errors='coerce').fillna(np.inf) <= v
def mask(d, known):
    d = d.copy(); K = {r.column: keep(d, r.rule) for r in known.itertuples() if r.known == 'partly' and r.column in d}
    for r in known.itertuples():
        if r.column not in d: continue
        if r.known == 'no': d[r.column] = np.nan
        elif r.column in K:
            v = getattr(r, 'otherwise', np.nan); hide = ~K[r.column] & d[r.column].notna()
            d[r.column] = d[r.column].astype(object).where(~hide, v if pd.notna(v) else np.nan)
    return d
def check(folder, held, known, version='raw'):
    y = alive(held); x = layout(new(held), version); flags = []; i = {}
    try: full, real = run(folder, x), run(folder, mask(x, known))
    except Exception as e: return ['It does not run properly on new patients'], {'error': str(e)[-200:]}
    i.update(auc=roc_auc_score(y, real), claim=float(json.load(open(folder + '/claim.json'))['expected_auc']), changed=float((np.abs(full - real) > .001).mean()), ece5=ece(y, real, 5), brier=((real - y) ** 2).mean(), brier_avg=y.mean() * (1 - y.mean()))
    if i['changed'] > .01: flags.append('Its answers change when information you would not have yet is removed')
    if i['claim'] - i['auc'] > .05: flags.append('It promised more than it delivers')
    if i['ece5'] > .07: flags.append('Its percentages do not match what really happens')
    if i['brier'] >= i['brier_avg']: flags.append('It is no better than giving every patient the average')
    return flags, i
