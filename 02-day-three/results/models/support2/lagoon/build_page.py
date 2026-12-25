import json
M=open('/srv/b/lagoon/model/model.json').read()
N=[('age','Age (years)',18,101),('aps','Overall severity score on day 3 (APACHE III, without coma part)',1,143),('scoma','Coma score on day 3 (0 = fully awake, 100 = deepest coma)',0,100),('hday','Day of the hospital stay when tracking began (1 = first day)',1,148),('num.co','Number of other long-term illnesses',0,9),
('meanbp','Mean arterial blood pressure',0,187),('hrt','Heart rate (per minute)',0,300),('resp','Breathing rate (per minute)',0,90),('temp','Temperature (°C)',31,42),
('wblc','White blood cells (thousands per µL)',0,129),('pafi','Oxygen ratio, PaO2/FiO2',31,890),('alb','Albumin (g/dL)',.6,10),('bili','Bilirubin (mg/dL)',.1,55),('crea','Creatinine (mg/dL)',.2,14.7),('sod','Sodium (mmol/L)',110,181),('ph','Blood pH (arterial)',6.83,7.77),('glucose','Glucose (mg/dL)',1,1051),('bun','Blood urea nitrogen, BUN (mg/dL)',1,300),('urine','Urine in 24 hours (mL)',0,9000)]
def num(k): 
    k,l,a,b=next(x for x in N if x[0]==k); return f'<label>{l}<input type="number" step="any" inputmode="decimal" data-k="{k}" data-min="{a}" data-max="{b}"><small></small></label>'
def sel(k,l,o): return f'<label>{l}<select data-k="{k}"><option value="">Not known</option>'+''.join(f'<option value="{v}">{t}</option>' for v,t in o)+'</select></label>'
yn=[('0','No'),('1','Yes')]
dz=[('ARF/MOSF w/Sepsis','Lung or multi-organ failure with sepsis'),('MOSF w/Malig','Multi-organ failure with cancer'),('CHF','Heart failure'),('COPD','Chronic lung disease (COPD)'),('Cirrhosis','Liver cirrhosis'),('Coma','Coma'),('Lung Cancer','Lung cancer'),('Colon Cancer','Colon cancer')]
adl=[(str(i),f'{i}'+(' (no help needed)' if i==0 else ' (needs help with everything)' if i==7 else '')) for i in range(8)]
main=num('age')+sel('sex','Sex',[('female','Female'),('male','Male')])+sel('dzgroup','Main illness',dz)+sel('ca','Cancer',[('no','No'),('yes','Yes, not spread'),('metastatic','Yes, spread (metastatic)')])+num('aps')+num('scoma')+sel('dnr','"Do not resuscitate" order in place by day 3?',[('no dnr','No'),('before','Yes, from before tracking began'),('after','Yes, written on days 1 to 3')])+num('hday')
act=sel('adlp','Patient\'s own answer: daily activities they need help with',adl).replace('Not known','Patient could not answer / not asked')+sel('adls','Family\'s answer: daily activities the patient needs help with',adl).replace('Not known','Not asked')
oth=num('num.co')+sel('diabetes','Diabetes',yn)+sel('dementia','Dementia',yn)
lab=''.join(num(x[0]) for x in N[5:])
JS=r'''
function score(row){ // row: raw values keyed by spreadsheet column name; same rules as features.py
  const n=k=>{const v=row[k];return v===''||v==null||!isFinite(+v)?NaN:+v}, g=row.dzgroup||'';
  const G=['ARF/MOSF w/Sepsis','CHF','COPD','Cirrhosis','Colon Cancer','Coma','Lung Cancer','MOSF w/Malig'];
  const pick=(m,v)=>v in m?m[v]:NaN;
  const x=M.features.map(f=>{
    if(f==='male')return pick({male:1,female:0},row.sex);
    if(/^dz\d$/.test(f))return G.includes(g)?+(G[+f[2]]===g):NaN;
    if(f==='ca')return pick({no:0,yes:1,metastatic:2},row.ca);
    if(f==='dnr3')return pick({'no dnr':0,before:1,after:1},row.dnr);
    if(f==='dnr_before')return pick({'no dnr':0,before:1,after:0},row.dnr);
    return n(f==='num_co'?'num.co':f)});
  let sum=0;
  for(const trees of M.models){let s=0;
    for(const [F,T,L,R,D,V] of trees){let i=F.length?0:-1;
      while(i>=0){const v=x[F[i]];i=(Number.isNaN(v)?D[i]:v<=T[i])?L[i]:R[i]}
      s+=V[~i]}
    sum+=1/(1+Math.exp(-s))}
  return sum/M.models.length}
'''
UI=r'''
const els=[...document.querySelectorAll('[data-k]')],out=document.getElementById('out');
document.getElementById('f').addEventListener('submit',e=>{e.preventDefault();
  const row={};let filled=0,odd=0,bad=0;
  for(const el of els){const note=el.parentElement.querySelector('small');if(note)note.textContent='';
    if(el.validity.badInput){bad++;note.textContent='Please type a number.';continue}
    row[el.dataset.k]=el.value;if(el.value!==''){filled++;
      if(el.dataset.min&&(+el.value<+el.dataset.min||+el.value>+el.dataset.max)){odd++;note.textContent=`Outside the range in the data (${el.dataset.min} to ${el.dataset.max}). Check the number and the unit.`}}}
  if(bad){out.innerHTML='<p>Some boxes do not hold a number. Please fix them first.</p>';return}
  if(!filled){out.innerHTML='<p>Fill in at least a few boxes first.</p>';return}
  const p=Math.round(score(row)*100);
  const missing=['age','dzgroup','ca','aps','scoma','dnr'].filter(k=>!row[k]).length;
  out.innerHTML=`<p class="big">${p}%</p><p>chance of being alive after six months.</p><p>Of 100 patients given this number, about ${p} would be alive and ${100-p} would have died.</p>`+
   (missing?`<p class="warn">${missing} of the 6 most important boxes ${missing>1?'are':'is'} empty, so this is a rougher guess.</p>`:'')+
   (odd?'<p class="warn">Some numbers look unusual. See the notes under the boxes.</p>':'');
  out.scrollIntoView({behavior:'smooth',block:'nearest'})});
document.getElementById('f').addEventListener('reset',()=>{out.innerHTML='<p>The result will appear here.</p>';document.querySelectorAll('small').forEach(s=>s.textContent='')});
'''
H=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Six-month survival estimate</title><style>
body{{font:16px/1.5 system-ui,sans-serif;margin:0;background:#f5f6f4;color:#1d2a2a}}main{{max-width:860px;margin:auto;padding:24px 16px 48px}}h1{{font-size:1.7rem;margin:0 0 4px}}h2{{font-size:1.05rem;margin:28px 0 10px}}
.g{{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:14px 20px;align-items:end}}label{{display:block;font-size:.92rem}}input,select{{display:block;box-sizing:border-box;width:100%;margin-top:4px;padding:9px;font:inherit;border:1px solid #8b9a98;border-radius:6px;background:#fff;color:inherit}}
small{{color:#9a3b12}}button{{font:inherit;padding:11px 20px;margin:24px 8px 0 0;border-radius:6px;border:1px solid #14585a;background:#14585a;color:#fff;cursor:pointer}}button[type=reset]{{background:none;color:#14585a}}:focus-visible{{outline:3px solid #e0a030;outline-offset:1px}}
#out{{margin-top:20px;padding:14px 20px;background:#fff;border:1px solid #c6cfcd;border-radius:8px}}.big{{font-size:3rem;font-weight:700;line-height:1.1;margin:4px 0}}.warn{{color:#9a3b12}}</style></head><body><main>
<h1>Six-month survival estimate</h1><p>For very ill hospital patients, on day 3. Leave a box empty if you don't know the answer. Nothing you type leaves this computer.</p>
<form id="f"><h2>Most important</h2><div class="g">{main}</div><h2>Daily activities (0 to 7)</h2><div class="g">{act}</div><h2>Other illnesses</h2><div class="g">{oth}</div><h2>Measurements on day 3</h2><div class="g">{lab}</div>
<button type="submit">Show the chance</button><button type="reset">Clear</button></form><div id="out" aria-live="polite"><p>The result will appear here.</p></div>
<h2>How far to trust it</h2><p>In testing, it was on the right side of 50% for about 73 of 100 patients, so it was wrong for about 27. It learned from patients treated in the early 1990s. Use it to learn or to start a conversation with a doctor, never to decide on someone's care.</p>
</main><script>const M={M};{JS}{UI}</script></body></html>'''
open('/srv/b/lagoon/patient_page.html','w').write(H)
