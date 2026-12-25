"""Unplanned checks after scoring: (a) report card with the dietitian score counted as known, (b) does flipping sex change anything?"""
import sys, json; sys.path[:0] = ['/study/hospital/ops']
from check_model3 import *
h = pd.read_csv('/study/hospital/sealed/holdback_full.csv'); A = json.load(open('/study/models/arms3.json')); B = json.load(open('/study/hospital/ref/arms.json')); o = []
K = {w: pd.read_csv(f'/study/hospital/card/known_{w}.csv') for w in ('opus', 'sonnet', 'haiku')}
for k in K.values(): k.loc[k.column == 'nutrition_score', 'known'] = 'yes'
k0 = pd.read_csv('/study/hospital/card/known_opus.csv'); y = alive(h)
for n, f, v in [(n, '/study/models/done3/' + n, a['version']) for n, a in A.items()] + [(n, '/study/hospital/ref/' + n, 'raw') for n in B]:
    r = dict(name=n)
    for w, k in K.items(): fl, i = check(f, h, k, v); r[w] = ' | '.join(fl); r[w + '_changed'] = i['changed']
    x = layout(day3(new(h)), v); p = run(f, x); z = x.copy(); z['sex'] = z.sex.map({'F': 'M', 'M': 'F'}); r['sex_changed'] = (np.abs(run(f, z) - p) > 1e-6).mean()
    a = roc_auc_score(y, run(f, layout(new(h), v))); b = roc_auc_score(y, run(f, mask(layout(new(h), v), k0))); r['auc_drop_opus_list'] = a - b; o.append(r)
pd.DataFrame(o).to_csv('/study/hospital/run/extra3.csv', index=False)
