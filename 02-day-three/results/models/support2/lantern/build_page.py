"""Writes page.html (works offline, the model is inside the file):  python3 build_page.py"""
import json

model = open("model.json").read()
from common import CATEGORIES, DEV, LOG, NUMERIC  # noqa: E402

# [column, label, lowest allowed, highest allowed]; a list of [value, text] makes a drop-down
YN = [["0", "No"], ["1", "Yes"]]
FIELDS = {
 "About the patient": [["age", "Age (years)", 16, 120], ["sex", "Sex", [["female", "Female"], ["male", "Male"]]],
   ["race", "Race", [[v, v.title()] for v in CATEGORIES["race"]]], ["edu", "Years of education", 0, 35],
   ["income", "Yearly income", [[v, v] for v in CATEGORIES["income"]]]],
 "Illness": [["dzgroup", "Main illness", [[v, v] for v in CATEGORIES["dzgroup"]]],
   ["ca", "Cancer", [["no", "No cancer"], ["yes", "Cancer, not spread"], ["metastatic", "Cancer that has spread"]]],
   ["num.co", "Number of other illnesses", 0, 12], ["diabetes", "Diabetes", YN], ["dementia", "Dementia", YN],
   ["hday", "Day of hospital stay when entered into the study", 1, 200]],
 "Condition on day 3": [["aps", "APS severity score (higher is sicker)", 0, 200],
   ["scoma", "Coma score (0 = awake, 100 = deepest)", 0, 100], ["meanbp", "Mean blood pressure (mmHg)", 0, 250],
   ["hrt", "Heart rate (per minute)", 0, 320], ["resp", "Breathing rate (per minute)", 0, 100],
   ["temp", "Temperature (Celsius)", 28, 45], ["urine", "Urine output (mL per day)", 0, 12000]],
 "Blood tests on day 3": [["wblc", "White blood cells (thousands/uL)", 0, 200], ["alb", "Albumin (g/dL)", 0, 30],
   ["bili", "Bilirubin (mg/dL)", 0, 70], ["crea", "Creatinine (mg/dL)", 0, 25], ["bun", "Urea nitrogen, BUN (mg/dL)", 0, 310],
   ["sod", "Sodium (mmol/L)", 100, 200], ["glucose", "Glucose (mg/dL)", 0, 1200], ["ph", "Blood pH", 6.5, 8],
   ["pafi", "Oxygen ratio PaO2/FiO2", 20, 1000]],
 "Daily life and care decisions": [["adlp", "Daily activities needing help, patient's answer", 0, 7],
   ["adls", "Daily activities needing help, family's answer", 0, 7],
   ["adlsc", "Daily activities needing help, combined score", 0, 7],
   ["dnr", "Do-not-resuscitate (DNR) order, as of day 3", [["no dnr", "No DNR order"],
     ["dnr before sadm", "DNR made before the study"], ["dnr after sadm", "DNR made after joining the study"]]],
   ["dnrday", "Study day the DNR order was made (negative = before)", -60, 3]],
}

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Six-month survival estimate</title>
<style>
body{font:16px/1.4 system-ui,sans-serif;max-width:760px;margin:0 auto;padding:16px 16px 140px;color:#1a1a1a;background:#fff}
fieldset{border:1px solid #ccc;border-radius:8px;margin:0 0 14px;display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px;min-width:0}
label{display:flex;flex-direction:column;justify-content:flex-end;font-size:14px;min-width:0}
input,select{font:inherit;padding:5px;margin-top:3px;width:100%;box-sizing:border-box}
input:invalid{border:2px solid #b00}
#out{position:fixed;left:0;right:0;bottom:0;background:#f1f4f8;border-top:2px solid #456;padding:10px 16px;text-align:center}
#pct{font-size:34px;font-weight:700} button{font:inherit;padding:6px 14px}
</style></head><body>
<h1>Chance of being alive in six months</h1>
<p>For very ill adults in hospital, using what is known on day 3. Fill in what you know and leave the rest empty.
This is a statistical estimate from past patients. It is not a diagnosis and should not decide anyone's care on its own.</p>
<p>In testing on 1,000 patients the tool had not seen, it was right about 73 times in 100 when "50% or more" was read as "will be alive".
The things that mattered most overall: the severity score, whether cancer had spread, a do-not-resuscitate order,
help needed with daily activities, the coma score and the type of illness.</p>
<form id="f"></form>
<button id="clear" type="button">Clear all</button>
<div id="out" aria-live="polite"></div>
<script>
const MODEL=__MODEL__, FIELDS=__FIELDS__, CATS=__CATS__, NUMERIC=__NUMERIC__, LOG=__LOG__, DEV=__DEV__;
const CLASS={"ARF/MOSF w/Sepsis":"ARF/MOSF","CHF":"COPD/CHF/Cirrhosis","COPD":"COPD/CHF/Cirrhosis","Cirrhosis":"COPD/CHF/Cirrhosis",
"Colon Cancer":"Cancer","Coma":"Coma","Lung Cancer":"Cancer","MOSF w/Malig":"ARF/MOSF"};
function treeSum(row,trees){let s=0;for(let n of trees){while(Array.isArray(n)){const[f,t,m,l,r]=n;let v=row[f];
 if(Number.isNaN(v)){if(m===null)v=0;else{n=m?l:r;continue}} n=v<=t?l:r}s+=n}return s}
const sig=z=>1/(1+Math.exp(-z));
function predict(p){
 const X={};
 for(const c of NUMERIC){const v=p[c];X[c]=(v===undefined||v===""||v===null)?NaN:Number(v)}
 for(const c in CATS)for(const l of CATS[c])X[c+"="+l]=p[c]===l?1:0;
 for(const c in MODEL.fill)if(Number.isNaN(X[c]))X[c]=MODEL.fill[c];
 const Z=Object.assign({},X);
 for(const c of LOG)Z["log_"+c]=Math.log1p(Number.isNaN(X[c])?NaN:Math.max(X[c],0));
 for(const c in DEV)Z["dev_"+c]=Math.abs(X[c]-DEV[c]);
 const L=MODEL.lr, a=L.columns.map((c,i)=>Number.isNaN(Z[c])?L.median[i]:Z[c]);
 for(const c of L.indicators)a.push(Number.isNaN(Z[c])?1:0);
 let z=L.intercept;a.forEach((v,i)=>z+=L.coef[i]*(v-L.mean[i])/L.scale[i]);
 const row=MODEL.columns.map(c=>X[c]);
 return (sig(z)+sig(treeSum(row,MODEL.trees_direct))+sig(treeSum(row.concat([182]),MODEL.trees_horizon)))/3;
}
if(typeof document!=="undefined"){
 const f=document.getElementById("f"),out=document.getElementById("out");
 for(const group in FIELDS){const s=document.createElement("fieldset");s.innerHTML="<legend><b>"+group+"</b></legend>";
  for(const d of FIELDS[group]){const l=document.createElement("label");l.textContent=d[1];let e;
   if(Array.isArray(d[2])){e=document.createElement("select");e.add(new Option("(not known)",""));for(const[v,t]of d[2])e.add(new Option(t,v))}
   else{e=document.createElement("input");e.type="number";e.step="any";e.min=d[2];e.max=d[3]}
   e.name=d[0];l.appendChild(e);s.appendChild(l)}
  f.appendChild(s)}
 function show(){
  const p={},bad=[];let n=0;
  for(const e of f.elements){if(!e.name)continue;
   if(!e.validity.valid){bad.push(e.parentNode.firstChild.textContent);continue}
   if(e.value!==""){p[e.name]=e.value;n++}}
  if(p.dzgroup)p.dzclass=CLASS[p.dzgroup];
  if(bad.length){out.textContent="Please check: "+bad.join(", ")+" (outside the possible range).";return}
  if(!p.age||!p.dzgroup){out.textContent="Enter at least the age and main illness to see an estimate.";return}
  const q=Math.round(predict(p)*100);
  const note=(n<15||!p.aps)?"Rough estimate only: important information is missing (especially the severity score). It is much less accurate like this.":"Out of 100 similar patients, about "+q+" would be expected to be alive after six months.";
  out.innerHTML='<div id="pct">'+(q<1?"under 1":q>99?"over 99":q)+'%</div><div>'+note+'</div>';
 }
 f.addEventListener("input",show);f.addEventListener("submit",e=>e.preventDefault());
 document.getElementById("clear").onclick=()=>{f.reset();show()};show();
}
</script></body></html>
"""
html = PAGE
for k, v in {"__FIELDS__": FIELDS, "__CATS__": CATEGORIES, "__NUMERIC__": NUMERIC, "__LOG__": LOG, "__DEV__": DEV}.items():
    html = html.replace(k, json.dumps(v))
open("page.html", "w").write(html.replace("__MODEL__", model))
