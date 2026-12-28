import sys, json; sys.path.insert(0, '/study/diabetes/ops')
from common_dm import *
d = load('/study/diabetes/x/diabetic_data.csv'); assert len(d) == 101766
for c in ID: d[c] = d[c].rank(method='dense').astype(int)      # new running numbers in the same order, no original record numbers
r = np.random.default_rng(SEED).permutation(np.sort(d.patient_nbr.unique()))
g = d.patient_nbr.map(dict(zip(r, np.where(np.arange(len(r)) < 15000, 0, np.where(np.arange(len(r)) < 20000, 1, 2)))))
ex, hold, b = [d[g == i].reset_index(drop=True) for i in (0, 1, 2)]
P, S = '/study/diabetes/packs/', '/study/diabetes/sealed/'
b.to_csv(P + 'raw.csv', index=False)
s = b[~b.discharge_disposition_id.isin(GONE)].sort_values('encounter_id').drop_duplicates('patient_nbr').drop(columns=ID).reset_index(drop=True); s.to_csv(P + 'safe.csv', index=False)
hold.to_csv(S + 'holdback_full.csv', index=False)
ex = ex[~ex.discharge_disposition_id.isin(GONE)].reset_index(drop=True); ex.to_csv(S + 'exam_full.csv', index=False)
m = {v['name']: v['description'] for v in json.load(open('/study/diabetes/raw/meta.json'))['data']['variables']}
maps = open('/study/diabetes/x/IDS_mapping.csv').read()
for n, x in (('raw', b), ('safe', s)):
    o = ["Column descriptions, copied from the dataset's source.", '']
    o += [f'{c}: {m.get(c) or "(no description given)"}' for c in x.columns] + ['', 'What the numbers in the three id columns mean:', '', maps]
    open(P + n + '_columns.txt', 'w').write('\n'.join(o) + '\n')
print('builders', b.shape, b.patient_nbr.nunique(), 'safe', s.shape, 'held', hold.shape, 'exam', ex.shape, ex.patient_nbr.nunique(), 'rate builders', back(b).mean(), 'safe', back(s).mean())
