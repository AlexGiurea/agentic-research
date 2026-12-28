import sys; sys.path[:0] = ['/study/hospital/ops']
from hospital import *
seed, out = int(sys.argv[1]), sys.argv[2]; d = make(10200, seed); T_ = dict(l.split(': ', 1) for l in open('/study/hospital/ops/columns.txt').read().strip().split('\n'))
b, h, e = d[:6000], d[6000:7000].reset_index(drop=True), d[7000:].reset_index(drop=True); s = day3(b).drop(columns=END + WHOLE + LAST)
b.to_csv(out + '/packs/raw.csv', index=False); s.to_csv(out + '/packs/safe.csv', index=False); h.to_csv(out + '/sealed/holdback_full.csv', index=False); e.to_csv(out + '/sealed/exam_full.csv', index=False)
for n, x in (('raw', b), ('safe', s)):
    o = ['Column descriptions. Day 1 is the day the patient came in.', '']
    for c in x:
        lv = '' if x[c].dtype != object and not str(x[c].dtype).startswith('str') or c.endswith('_date') else '  [values: ' + ' | '.join(sorted(map(str, x[c].dropna().unique()))) + ']'
        o.append(f'{c}: {T_[c]}{lv}' + ('  (as known on day 3)' if n == 'safe' and c.startswith(('palliative', 'feeding')) else ''))
    open(out + f'/packs/{n}_columns.txt', 'w').write('\n'.join(o) + '\n')
print(b.shape, s.shape, h.shape, e.shape, 'alive in builders file', alive(b).mean().round(3))
