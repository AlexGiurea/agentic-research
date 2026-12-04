import os, shutil, json, fitz
from PIL import Image
R='showcase'; P='deploy/public'
for d in ('files','reveal'):
    if os.path.exists(f'{R}/{d}'): shutil.rmtree(f'{R}/{d}')
    shutil.copytree(f'{P}/{d}', f'{R}/{d}')
shutil.copy(f'{P}/state.en.json', f'{R}/data.json')
n=0
for a in os.listdir(f'{R}/files'):
    os.makedirs(f'{R}/thumbs/{a}', exist_ok=True)
    for f in os.listdir(f'{R}/files/{a}'):
        im=Image.open(f'{R}/files/{a}/{f}').convert('RGB'); im.thumbnail((340,340)); im.save(f'{R}/thumbs/{a}/{f}', quality=72); n+=1
os.makedirs(f'{R}/paper', exist_ok=True); os.makedirs(f'{R}/fig', exist_ok=True)
for f in os.listdir('paper'):
    if f.endswith('.pdf'): shutil.copy(f'paper/{f}', f'{R}/paper/{f}')
for f in os.listdir('paper/fig'): shutil.copy(f'paper/fig/{f}', f'{R}/fig/{f}')
doc=fitz.open('paper/AI_Missed_Spinal_Cyst_MRI_Photo_EN.pdf')
for i,pg in enumerate(doc):
    pm=pg.get_pixmap(matrix=fitz.Matrix(2,2)); im=Image.frombytes('RGB',(pm.width,pm.height),pm.samples); im.save(f'{R}/paper/p{i+1:02d}.jpg', quality=80)
print(n,'thumbs',len(doc),'pages')
for f in os.listdir(f'{R}/reveal')+os.listdir(f'{R}/fig'):
    p=f'{R}/reveal/{f}' if os.path.exists(f'{R}/reveal/{f}') else f'{R}/fig/{f}'
    print(f, Image.open(p).size, os.path.getsize(p)//1024,'KB')
s=json.load(open(f'{R}/data.json',encoding='utf-8'))
print({k['kind'] for a in s['agents'] for k in a['feed']})
print(round(sum(a['finished_at']-a['launched_at'] for a in s['agents'])/3600,1),'agent-hours', round((s['now']-s['started_at'])/3600,1))
