import sys; sys.path.insert(0, '/study/support2/ops')
import zipfile, html, re
from common import *
d = pd.read_csv(zipfile.ZipFile('/study/support2/source/s.zip').open('support2.csv')).reset_index(drop=True)
assert len(d) == 9105
r = np.random.default_rng(SEED).permutation(9105)
ex, dev = d.iloc[r[:3200]].reset_index(drop=True), d.iloc[r[3200:]]
hold, build = dev.iloc[:1000].reset_index(drop=True), dev.iloc[1000:].reset_index(drop=True)
P, S = '/study/support2/packs/', '/study/support2/sealed/'
b = build.drop(columns=WITHHELD)
b.to_csv(P + 'raw.csv', index=False); s = safe(b); s.to_csv(P + 'safe.csv', index=False)
ex.insert(0, 'k', range(3200)); ex.to_csv(S + 'exam_full.csv', index=False)
hold.to_csv(S + 'holdback_full.csv', index=False)
# official labels, copied from hbiostat.org/data/repo/csupport2
t = open('/study/support2/ops/cb.html', errors='replace').read()
rows = [[html.unescape(re.sub(r'<(?!\d)[^>]+>', '', c)).strip() for c in re.findall(r'<td[^>]*>(.*?)</td>', x, flags=re.S)] for x in re.split(r'<tr[^>]*>', t)]
lab = {}
for x in rows:
    if len(x) >= 2 and x[0] in d.columns: lab.setdefault(x[0], x[1])
for name, cols in (('raw', b.columns), ('safe', s.columns)):
    out = ['Column descriptions, copied from the dataset\'s source.', '']
    for c in cols:
        lv = '' if pd.api.types.is_numeric_dtype(b[c]) else '  [values: ' + ' | '.join(sorted(map(str, b[c].dropna().unique()))) + ']'
        if name == 'safe' and c in ('dnr', 'dnrday'): lv += '  (as known on study day 3)'
        out.append(f'{c}: {lab.get(c) or "(no description given)"}{lv}')
    open(P + name + '_columns.txt', 'w').write('\n'.join(out) + '\n')
print(b.shape, s.shape, ex.shape, hold.shape)
print(open(P + 'raw_columns.txt').read())
print(s.dnr.value_counts(dropna=False).to_dict(), s.dnrday.describe().to_dict())
