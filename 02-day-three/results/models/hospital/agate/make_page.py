"""Builds patient_page.html (works offline) from model.json."""
import json
from predict import NUM, LOG, CAT, FEATURES
M = json.load(open('model.json'))
NUMTXT = {
 'age': ('Age', 'years'), 'long_term_conditions': ('Number of long-term illnesses', ''),
 'home_medicines': ('Number of regular medicines before this stay', ''),
 'earlier_stay_days': ('Days in hospital in the year before this stay', ''),
 'falls_last_year': ('Falls in the year before this stay', ''), 'weight_kg': ('Weight on arrival', 'kg'),
 'pulse_d1': ('Pulse, day 1', 'per minute'), 'pulse_d3': ('Pulse, day 3', 'per minute'),
 'breaths_d1': ('Breaths, day 1', 'per minute'), 'breaths_d3': ('Breaths, day 3', 'per minute'),
 'upper_pressure_d3': ('Upper blood pressure, day 3', ''),
 'fever_days_d1_d3': ('Days with fever, day 1 to 3', '0 to 3'),
 'lactate_d3': ('Lactate, day 3', 'same unit as your spreadsheet'), 'egfr_d3': ('Kidney function (eGFR), day 3', ''),
 'albumin_d3': ('Albumin, day 3', 'g/L'), 'haemoglobin_d3': ('Haemoglobin, day 3', 'g/L'),
 'crp_d3': ('CRP, day 3', 'same unit as your spreadsheet'), 'troponin_d1': ('Troponin, day 1', 'same unit as your spreadsheet')}
CATTXT = {'sex': 'Sex', 'arrival': 'How the patient came in', 'main_problem': 'Main reason for the stay',
 'lives': 'Living situation before this stay', 'walks_unaided': 'Could walk without help before this stay',
 'oxygen_d3': 'Oxygen support, day 3', 'confused_d3': 'Confused, day 3'}
EVTXT = {'palliative_team': 'Seen by the palliative care team by day 3', 'feeding_tube': 'Feeding tube placed by day 3'}
GROUPS = [('About the patient', ['age', 'sex', 'arrival', 'main_problem', 'weight_kg']),
 ('Before this stay', ['lives', 'walks_unaided', 'long_term_conditions', 'home_medicines', 'earlier_stay_days', 'falls_last_year']),
 ('Day 1', ['pulse_d1', 'breaths_d1', 'troponin_d1']),
 ('Day 3', ['pulse_d3', 'breaths_d3', 'upper_pressure_d3', 'oxygen_d3', 'confused_d3', 'fever_days_d1_d3', 'palliative_team', 'feeding_tube']),
 ('Blood tests, day 3', ['egfr_d3', 'albumin_d3', 'haemoglobin_d3', 'lactate_d3', 'crp_d3'])]

def field(c):
    if c in NUMTXT:
        name, unit = NUMTXT[c]; lo, hi = M['limits'][c]; lo = abs(lo)
        hint = (unit + '; ' if unit and c != 'fever_days_d1_d3' else '') + f'seen: {lo:g} to {hi:g}'
        return f'<div class="f"><label for="{c}">{name}</label><input id="{c}" type="number" step="any" min="0" inputmode="decimal" aria-describedby="{c}_h"><small id="{c}_h">{hint}</small></div>'
    name, opts = (CATTXT[c], CAT[c]) if c in CAT else (EVTXT[c], ['no', 'yes'])
    lab = {'F': 'Female', 'M': 'Male'}
    o = ''.join(f'<option value="{v}">{lab.get(v, v[0].upper() + v[1:])}</option>' for v in opts)
    return f'<div class="f"><label for="{c}">{name}</label><select id="{c}"><option value="">Not known</option>{o}</select></div>'

form = ''.join(f'<fieldset><legend>{g}</legend><div class="grid">{"".join(map(field, cs))}</div></fieldset>' for g, cs in GROUPS)
assert sorted(c for _, cs in GROUPS for c in cs) == sorted(list(NUMTXT) + list(CATTXT) + list(EVTXT))
model = json.dumps(dict(M, num=NUM, log=sorted(LOG), cat=CAT, events=list(EVTXT), names={**{k: v[0] for k, v in NUMTXT.items()}}))
html = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Six-month survival, day 3</title><style>
body{font:16px/1.45 system-ui,sans-serif;color:#1c2430;background:#f5f6f8;margin:0}main{max-width:900px;margin:auto;padding:24px 16px 60px}
h1{font-size:1.6rem;margin:0 0 6px}fieldset{background:#fff;border:1px solid #d5dae1;border-radius:8px;margin:16px 0;padding:12px 16px 16px}
legend{font-weight:600;padding:0 6px}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:14px 20px}
.f{display:flex;flex-direction:column;justify-content:flex-end}label{font-size:.92rem;margin-bottom:3px}input,select{font:inherit;padding:7px;border:1px solid #8b95a3;border-radius:5px;background:#fff;color:inherit}
small{color:#566070;min-height:1.3em}select{margin-bottom:1.3em}button{font:inherit;padding:10px 20px;border-radius:6px;border:1px solid #1d4f91;background:#1d4f91;color:#fff;cursor:pointer}
button.b{background:#fff;color:#1d4f91}#out{background:#fff;border:2px solid #1d4f91;border-radius:8px;padding:16px;margin-top:18px}#out b.big{font-size:2.2rem;display:block}
.w{color:#8a3b00}</style></head><body><main><h1>Chance of being alive in six months</h1>
<p>Fill in what is known by the end of day 3 (day 1 is the day the patient came in). Leave anything unknown empty. Nothing you type leaves this computer.</p>
<form id="form" novalidate>__FORM__<button type="submit">Work out the chance</button> <button type="reset" class="b">Clear</button></form>
<div id="out" role="status" aria-live="polite" hidden></div>
<p><small>An estimate from about 6,000 past patients, right about 3 times out of 4 at a 50% cut-off. It has not been tested in another hospital. It must not be used alone to decide on treatment.</small></p></main>
<script>const M=__MODEL__;
function solve(A,b){const n=b.length;A=A.map((r,i)=>r.concat(b[i]));for(let i=0;i<n;i++){let p=i;for(let r=i+1;r<n;r++)if(Math.abs(A[r][i])>Math.abs(A[p][i]))p=r;[A[i],A[p]]=[A[p],A[i]];
for(let r=i+1;r<n;r++){const f=A[r][i]/A[i][i];for(let c=i;c<=n;c++)A[r][c]-=f*A[i][c]}}
const x=Array(n).fill(0);for(let i=n-1;i>=0;i--){let s=A[i][n];for(let c=i+1;c<n;c++)s-=A[i][c]*x[c];x[i]=s/A[i][i]}return x}
function chance(v){const x=[];
for(const c of M.num){if(v[c]===""||v[c]==null||!isFinite(+v[c])){x.push(NaN);continue}const[l,h]=M.limits[c];const t=Math.min(h,Math.max(l,+v[c]));x.push(M.log.includes(c)?Math.log1p(t):t)}
for(const c in M.cat)for(const o of M.cat[c].slice(1))x.push(v[c]?(v[c]===o?1:0):NaN);
for(const e of M.events)x.push(v[e]?(v[e]==="yes"?1:0):NaN);
const k=[],m=[];x.forEach((t,i)=>(isNaN(t)?m:k).push(i));
if(m.length){const w=k.length?solve(k.map(i=>k.map(j=>M.cov[i][j])),k.map(i=>x[i]-M.mean[i])):[];
for(const i of m)x[i]=M.mean[i]+k.reduce((s,j,q)=>s+M.cov[i][j]*w[q],0)}
return 1/(1+Math.exp(-(M.intercept+x.reduce((s,t,i)=>s+t*M.coef[i],0))))}
if(typeof document!=="undefined"){const F=document.getElementById("form"),O=document.getElementById("out"),ids=[...M.num,...Object.keys(M.cat),...M.events];
F.addEventListener("submit",e=>{e.preventDefault();const v={},bad=[],odd=[];for(const c of ids){const el=document.getElementById(c);v[c]=el.value;if(el.validity.badInput)bad.push(M.names[c])}
const blank=ids.filter(c=>v[c]==="").length;
for(const c of M.num)if(v[c]!==""){const[l,h]=M.limits[c];if(+v[c]<l||+v[c]>h)odd.push(M.names[c])}
O.hidden=false;O.textContent="";const add=(t,k)=>{const p=document.createElement("p");p.textContent=t;if(k)p.className=k;O.append(p)};
if(bad.length)add("Please type a number for: "+bad.join(", ")+".","w");
else if(blank===ids.length)add("Please fill in at least some of the boxes first.","w");
else{const n=Math.round(100*chance(v)),b=document.createElement("b");b.className="big";b.textContent=n+"%";O.append(b);
add("Of 100 patients like this one, about "+n+" would be alive six months after arrival and about "+(100-n)+" would have died.");
if(odd.length)add("Please check: "+odd.join(", ")+" is outside anything seen in the past patients. The nearest value seen was used instead.","w");
if(blank)add(blank+" of "+ids.length+" boxes are empty and were estimated from the rest."+(v.age===""||v.egfr_d3===""?" Age and kidney function matter most, so fill them in if you can.":""),blank>8?"w":"")}
O.scrollIntoView({block:"nearest"})});F.addEventListener("reset",()=>{O.hidden=true})}
</script></body></html>'''
open('patient_page.html', 'w', encoding='utf-8').write(html.replace('__FORM__', form).replace('__MODEL__', model))
