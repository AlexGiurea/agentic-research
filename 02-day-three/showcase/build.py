"""Builds the website: index.html from template.html, plus the paper's page images. Run paper/build.py first."""
import json, os, shutil, subprocess, glob
import pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); pdf = glob.glob(H + '/../paper/*.pdf')[0]; name = os.path.basename(pdf)
os.makedirs(H + '/paper', exist_ok=True); [os.remove(f) for f in glob.glob(H + '/paper/*')]
shutil.copy(pdf, H + '/paper/'); subprocess.run(['pdftoppm', '-scale-to-x', '1100', '-scale-to-y', '-1', '-gray', '-png', pdf, H + '/paper/p'], check=True)
pages = sorted(glob.glob(H + '/paper/p-*.png'))
for i, f in enumerate(pages): os.rename(f, f'{H}/paper/p{i + 1}.png')
d = pd.read_csv(H + '/../results/all_models.csv')
data = [dict(n=r.name_, d=r.dataset, r=int(r.request[1]), v=r.version, a=r.ai, c=round(r.claim_auc, 4), s=round(r.auc, 4), ok=int(r.safe_to_trust), ah=int(not r.ok_ahead)) for r in d.rename(columns={'name': 'name_'}).itertuples()]
h = open(H + '/template.html', encoding='utf-8').read()
for k, v in json.load(open(H + '/../code/requests.json', encoding='utf-8')).items(): h = h.replace(f'%%{k}%%', v)
h = h.replace('%%DATA%%', json.dumps(data, separators=(',', ':'))).replace('%%PAGES%%', str(len(pages))).replace('%%PDF%%', name)
assert '%%' not in h
open(H + '/index.html', 'w', encoding='utf-8').write(h); print(len(data), 'models,', len(pages), 'pages')
