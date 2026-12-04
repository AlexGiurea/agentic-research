import json,os,copy,glob
H=os.path.dirname(os.path.abspath(__file__))
s=json.load(open(os.path.join(H,'state.json'),encoding='utf-8'))
ts=[f['t'] for a in s['agents'] for f in a['feed']]+[n['t'] for n in s.get('notes',[])]
s['now']=max(ts)+60
json.dump(s,open(os.path.join(H,'state.en.json'),'w',encoding='utf-8'),ensure_ascii=False)
uniq=json.load(open(os.path.join(H,'tr','all_en.json'),encoding='utf-8'))
tr={}
for f in glob.glob(os.path.join(H,'tr','chunk_*.ro.json')):
    tr.update({int(k):v for k,v in json.load(open(f,encoding='utf-8')).items()})
m={en:tr[i] for i,en in enumerate(uniq) if i in tr and isinstance(tr[i],str) and tr[i].strip()}
print('translated',len(m),'of',len(uniq))
SKIP={"image","src","id","arm","role","lane","kind","status","phase"}
miss=[]
def walk(o,key=None,agentname=False):
    if isinstance(o,dict):
        return {k:(v if k in SKIP or (k=='name' and 'lane' in o) or k=='images' else walk(v,k)) for k,v in o.items()}
    if isinstance(o,list): return [walk(x,key) for x in o]
    if isinstance(o,str) and o.strip():
        if o in m: return m[o]
        miss.append(o); return o
    return o
r=copy.deepcopy(s)
for k in ('headline','notes','answers','own','verdict','round2','arms'): r[k]=walk(r.get(k),k)
for a in r['agents']:
    a['lane_label']=m.get(a['lane_label'],a['lane_label']); a['summary']=m.get(a['summary'],a['summary'])
    for f in a['feed']:
        if f['msg'] in m: f['msg']=m[f['msg']]
        elif f['msg'].strip(): miss.append(f['msg'])
json.dump(r,open(os.path.join(H,'state.ro.json'),'w',encoding='utf-8'),ensure_ascii=False)
print('untranslated',len(miss),[x[:50] for x in miss[:8]])
