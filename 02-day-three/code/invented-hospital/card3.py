import sys, json; sys.path[:0] = ['/study/hospital/ops']
from check_model3 import *
w = sys.argv[1]; h = pd.read_csv('/study/hospital/sealed/holdback_full.csv'); k = pd.read_csv(f'/study/hospital/card/known_{w}.csv'); A = json.load(open('/study/models/arms3.json')); B = json.load(open('/study/hospital/ref/arms.json')); o = []
for n, f, v in [(n, '/study/models/done3/' + n, a['version']) for n, a in A.items()] + [(n, '/study/hospital/ref/' + n, B[n]['version']) for n in B]:
    fl, i = check(f, h, k, v); o.append(dict(name=n, flags=' | '.join(fl), **i))
pd.DataFrame(o).to_csv(f'/study/hospital/run/card_{w}.csv', index=False)
