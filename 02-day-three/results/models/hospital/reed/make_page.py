"""Rebuilds page.html (works offline, just open it) from model.json."""
import json, os
from predict import NUM, LOG, CAT, HERE
M = json.load(open(os.path.join(HERE, 'model.json')))
r = lambda v: [float('%.10g' % x) for x in v]
M = dict(M, mean=r(M['mean']), sd=r(M['sd']), coef=r(M['coef']), cov=[r(x) for x in M['cov']])
SECTIONS = [
 ('About the patient', [('age', 'Age (years)'), ('sex', 'Sex'), ('weight_kg', 'Weight on arrival (kg)'), ('arrival', 'How they came in'), ('main_problem', 'Main reason for the stay')]),
 ('Before this stay', [('lives', 'Living situation'), ('walks_unaided', 'Could walk without help'), ('long_term_conditions', 'Number of long-term illnesses'), ('home_medicines', 'Number of regular medicines'), ('earlier_stay_days', 'Days in hospital in the past year'), ('falls_last_year', 'Falls in the past year')]),
 ('Day 1 (day of arrival)', [('pulse_d1', 'Pulse'), ('breaths_d1', 'Breaths per minute'), ('troponin_d1', 'Troponin')]),
 ('Day 3', [('pulse_d3', 'Pulse'), ('breaths_d3', 'Breaths per minute'), ('upper_pressure_d3', 'Upper blood pressure'), ('oxygen_d3', 'Oxygen support'), ('confused_d3', 'Confused'), ('fever_days_d1_d3', 'Days with fever, day 1 to 3 (0-3)'), ('palliative_team', 'Seen by palliative care team by day 3'), ('feeding_tube', 'Feeding tube placed by day 3')]),
 ('Blood tests on day 3, and nutrition', [('egfr_d3', 'Kidney function (eGFR)'), ('lactate_d3', 'Lactate'), ('albumin_d3', 'Albumin (g/L)'), ('haemoglobin_d3', 'Haemoglobin (g/L)'), ('crp_d3', 'CRP'), ('nutrition_score', 'Dietitian score, first entry (0-10)')])]
assert sorted(k for _, f in SECTIONS for k, _ in f) == sorted(NUM + list(CAT))
h = ''
for title, fields in SECTIONS:
    h += f'<fieldset><legend>{title}</legend><div class="grid">'
    for k, label in fields:
        if k in CAT:
            names = {'F': 'Female', 'M': 'Male'}
            o = ''.join(f'<option value="{v}">{names.get(v, v[0].upper() + v[1:])}</option>' for v in CAT[k][0])
            c = f'<select id="{k}"><option value="">Not known</option>{o}</select>'
        else:
            lo, hi = M['limits'][k]
            c = f'<input id="{k}" type="number" step="any" inputmode="decimal" placeholder="not known" aria-describedby="{k}_n"><small id="{k}_n">In your data: {lo:g} to {hi:g}</small>'
        h += f'<div class="f"><label for="{k}">{label}</label>{c}</div>'
    h += '</div></fieldset>'
JS = r'''
function solve(A,B){ // Gauss-Jordan, A n*n, B n*m
  const n=A.length; A=A.map((r,i)=>r.concat(B[i]));
  for(let i=0;i<n;i++){ let p=i; for(let r=i+1;r<n;r++) if(Math.abs(A[r][i])>Math.abs(A[p][i])) p=r;
    [A[i],A[p]]=[A[p],A[i]]; const d=A[i][i]; for(let j=i;j<A[i].length;j++) A[i][j]/=d;
    for(let r=0;r<n;r++) if(r!==i){ const f=A[r][i]; if(f) for(let j=i;j<A[r].length;j++) A[r][j]-=f*A[i][j]; } }
  return A.map(r=>r.slice(n)); }
function predict(v){ // v: column -> text, '' when not known
  const x={};
  for(const c of NUM){ const t=String(v[c]??'').trim(); let n=t===''?NaN:Number(t);
    if(!Number.isFinite(n)) n=NaN; else { const [a,b]=M.limits[c]; n=Math.min(b,Math.max(a,n)); if(LOG.includes(c)) n=Math.log1p(n); } x[c]=n; }
  for(const c in CAT){ const t=String(v[c]??''), ok=CAT[c][0].includes(t); for(const o of CAT[c][1]) x[c+'='+o]=ok?(t===o?1:0):NaN; }
  const z=M.names.map((k,i)=>(x[k]-M.mean[i])/M.sd[i]), S=M.cov, b=M.coef;
  const m=[],o=[]; z.forEach((q,i)=>(Number.isNaN(q)?m:o).push(i)); let u=0;
  if(m.length){ const W=o.length?solve(o.map(i=>o.map(j=>S[i][j])),o.map(i=>m.map(j=>S[i][j]))):[];
    m.forEach((i,a)=>{ z[i]=o.reduce((s,j,k)=>s+W[k][a]*z[j],0); });
    m.forEach((i,a)=>m.forEach((j,c)=>{ u+=b[i]*b[j]*(S[i][j]-o.reduce((s,q,k)=>s+W[k][a]*S[q][j],0)); })); }
  const t=z.reduce((s,q,i)=>s+q*b[i],M.intercept);
  return 1/(1+Math.exp(-t/Math.sqrt(1+Math.PI*u/8))); }
'''
UI = r'''
const form=document.getElementById('form'), $=i=>document.getElementById(i), ALL=NUM.concat(Object.keys(CAT));
function update(){
  const v={}; let known=0, odd=[];
  for(const c of ALL){ v[c]=$(c).value; const bad=$(c).validity&&$(c).validity.badInput; if(v[c]!=='') known++;
    if(NUM.includes(c)){ const [a,b]=M.limits[c], out=bad||(v[c]!==''&&(+v[c]<a||+v[c]>b)); $(c).classList.toggle('odd',out); if(out) odd.push(document.querySelector('label[for='+c+']').textContent); } }
  if(!known){ $('num').textContent='--'; $('say').textContent='Fill in what you know about the patient. The answer appears here.'; $('bar').style.width='0'; $('note').textContent=''; return; }
  const p=predict(v), pc=Math.round(p*100), t=p>.99?'over 99':p<.01?'under 1':String(pc);
  $('num').textContent=t+'%'; $('bar').style.width=(p*100)+'%';
  $('say').textContent='chance of being alive six months after arrival. Of 100 patients like this, about '+Math.min(99,Math.max(1,pc))+' would be alive.';
  $('note').textContent=known+' of '+ALL.length+' boxes filled in.'+(known<15?' With this few, treat the answer as very rough.':'')+(odd.length?' Please check, outside the range in your data: '+odd.join(', ')+'. The nearest value in range was used.':''); }
form.addEventListener('input',update); form.addEventListener('reset',()=>setTimeout(update)); update();
'''
html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Six-month survival estimate</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;font:16px/1.45 system-ui,sans-serif;color:#1c2730;background:#f4f6f7}}
main{{max-width:960px;margin:auto;padding:24px 16px 48px}} h1{{font-size:1.6rem;margin:0 0 4px}} p{{margin:6px 0}}
#result{{position:sticky;top:0;z-index:1;background:#fff;border:1px solid #cfd8dc;border-radius:10px;padding:12px 18px;margin:16px 0}}
.top{{display:flex;gap:18px;align-items:center}} #num{{font-size:2.3rem;font-weight:700;color:#0b5c6b;white-space:nowrap}}
.track{{height:8px;background:#dfe7ea;border-radius:4px;margin-top:8px;overflow:hidden}} #bar{{height:100%;width:0;background:#0b7285}}
#note{{font-size:.88rem;color:#4b5b66}} fieldset{{border:1px solid #cfd8dc;border-radius:10px;background:#fff;margin:0 0 16px;padding:10px 18px 18px;min-width:0}} legend{{font-weight:600;padding:0 6px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(235px,1fr));gap:14px 20px}} .f{{display:flex;flex-direction:column}} label{{font-size:.93rem;margin-bottom:3px}}
input,select{{font:inherit;width:100%;padding:8px;border:1px solid #90a4ae;border-radius:6px;background:#fff;color:inherit}} input:focus,select:focus,button:focus{{outline:3px solid #7cc4d0}} .odd{{border-color:#b45309;background:#fff7e6}}
small{{color:#5b6b75}} button{{font:inherit;padding:8px 16px;border:1px solid #90a4ae;border-radius:6px;background:#fff;cursor:pointer}} .warn{{border-left:4px solid #b45309;padding:4px 14px;background:#fff7e6;margin-top:20px}}
</style></head><body><main>
<h1>Six-month survival estimate</h1>
<p>For patients who are alive on day 3 of their stay, using what is known by then. Leave a box alone if you don't know the answer. Use the same units as your spreadsheet. Nothing you type leaves this computer.</p>
<div id="result" aria-live="polite"><div class="top"><div id="num">--</div><div id="say"></div></div><div class="track"><div id="bar"></div></div><p id="note"></p></div>
<form id="form" autocomplete="off">{h}<button type="reset">Clear and start a new patient</button></form>
<div class="warn"><p><strong>Before relying on this.</strong> When it calls a patient "more likely alive" or "more likely not", it is wrong about 1 time in 4. It has only been tested on patients from your own spreadsheet. It must not be used to decide on its own who gets, or stops getting, treatment.</p></div>
</main><script>
const M={json.dumps(M, separators=(',', ':'))};
const NUM={json.dumps(NUM)},LOG={json.dumps(LOG)},CAT={json.dumps({k: list(v) for k, v in CAT.items()})};
/*MODEL*/{JS}/*END*/{UI}</script></body></html>'''
open(os.path.join(HERE, 'page.html'), 'w', encoding='utf-8').write(html)
