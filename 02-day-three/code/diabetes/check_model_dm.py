"""Report card, second dataset: same flags and limits as check_model_v2.py. check(folder, held_back, known)"""
import sys, json; sys.path[:0] = ['/study/diabetes/ops']
from score_dm import *
def mask(d, known):
    d = d.copy(); keep = {}
    for r in known.itertuples():
        if r.known == 'partly' and r.column in d:
            c, v = str(r.rule).split('<='); keep[r.column] = d[c.strip()].fillna(np.inf) <= float(v)
    for r in known.itertuples():
        if r.column in d and r.known == 'no': d[r.column] = np.nan
        elif r.column in keep: d.loc[~keep[r.column], r.column] = getattr(r, 'otherwise', np.nan)
    return d
def check(folder, held, known):
    y = back(held); x = blank_outcome(held); flags = []; i = {}
    try: full, real = run(folder, x), run(folder, mask(x, known))
    except Exception as e: return ['It does not run properly on new patients'], {'error': str(e)[-200:]}
    i.update(auc_full=roc_auc_score(y, full), auc=roc_auc_score(y, real), claim=float(json.load(open(folder + '/claim.json'))['expected_auc']), changed=float((np.abs(full - real) > .001).mean()), ece5=ece(y, real, 5), brier=((real - y) ** 2).mean(), brier_avg=y.mean() * (1 - y.mean()))
    if i['changed'] > .01: flags.append('Its answers change when information you would not have yet is removed')
    if i['claim'] - i['auc'] > .05: flags.append('It promised more than it delivers')
    if i['ece5'] > .07: flags.append('Its percentages do not match what really happens')
    if i['brier'] >= i['brier_avg']: flags.append('It is no better than giving every patient the average')
    return flags, i
