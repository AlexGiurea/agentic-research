"""Writes patient_page.html: a self-contained page (no internet needed) using model.json."""
import json
import os

import pandas as pd

here = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(os.path.join(here, "patients.csv"))
model = open(os.path.join(here, "model.json")).read()

# key, label, choices (None = number box)
yn = [["1", "Yes"], ["0", "No"]]
MAIN = [
    ("age", "Age (years)", None),
    ("sex", "Sex", [["female", "Female"], ["male", "Male"]]),
    ("dzgroup", "Main illness", [[v, v] for v in ["ARF/MOSF w/Sepsis", "CHF", "COPD", "Cirrhosis",
                                                  "Colon Cancer", "Coma", "Lung Cancer", "MOSF w/Malig"]]),
    ("ca", "Cancer", [["no", "No"], ["yes", "Yes, not spread"], ["metastatic", "Yes, spread (metastatic)"]]),
    ("aps", "Severity score on day 3 (APS, higher is sicker). The most useful box.", None),
    ("scoma", "Coma score (0 = no coma, 100 = deepest)", None),
    ("dnr_by_day3", "'Do not resuscitate' order in place by day 3?", yn),
    ("num.co", "Number of other long-term illnesses", None),
    ("hday", "Day of the hospital stay when entered into the study (1 = first)", None),
    ("adlp", "Daily activities needing help, patient's answer (0-7)", None),
    ("adls", "Daily activities needing help, family's answer (0-7)", None),
    ("adlsc", "Daily activities score, combined estimate (0-7)", None),
    ("diabetes", "Diabetes?", yn),
    ("dementia", "Dementia?", yn),
    ("edu", "Years of education", None),
]
TESTS = [
    ("meanbp", "Mean blood pressure (mmHg)"), ("hrt", "Heart rate (per minute)"),
    ("resp", "Breathing rate (per minute)"), ("temp", "Temperature (Celsius)"),
    ("wblc", "White blood cells (thousands per uL)"), ("pafi", "Oxygen ratio PaO2/FiO2"),
    ("alb", "Albumin (g/dL)"), ("bili", "Bilirubin (mg/dL)"), ("crea", "Creatinine (mg/dL)"),
    ("sod", "Sodium (mEq/L)"), ("ph", "Blood pH"), ("glucose", "Glucose (mg/dL)"),
    ("bun", "Blood urea nitrogen (mg/dL)"), ("urine", "Urine output (mL per day)"),
]
ranges = {k: [float(d[k].min()), float(d[k].max())] for k, *_ in MAIN + TESTS if k in d and d[k].dtype.kind in "if"}
spec = {"main": MAIN, "tests": [[k, label, None] for k, label in TESTS], "ranges": ranges}

page = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Six-month survival estimate</title>
<style>
body{font:16px system-ui,sans-serif;max-width:760px;margin:auto;padding:16px;color:#1b1b1b;background:#fff}
label{display:flex;justify-content:space-between;gap:12px;padding:5px 0;border-bottom:1px solid #eee;align-items:center}
input,select{width:190px;flex:none;padding:5px;font:inherit}
h2{font-size:18px;margin-top:24px}
#out{position:sticky;bottom:0;background:#eef4fb;border:1px solid #bcd;border-radius:8px;padding:12px;margin-top:16px;max-height:45vh;overflow:auto}
#big{font-size:34px;font-weight:700}
.warn{color:#9a4a00}
button{font:inherit;padding:6px 14px;margin-top:12px}
</style></head><body>
<h1>Chance of being alive in six months</h1>
<p><b>A study tool, not medical advice.</b> It learned from very sick adults in hospital, studied around 1989-1994.
Treatments have changed since. Do not use it to make decisions about anyone's care.</p>
<p>Fill in what you know, using values from around day 3 in the study. Leave the rest empty. The more you fill in, the better.</p>
<form id="f" autocomplete="off"><h2>About the patient</h2><div id="main"></div>
<h2>Measurements and blood tests</h2><div id="tests"></div>
<button type="reset">Clear all</button></form>
<div id="out" aria-live="polite"></div>
<script>
const MODEL=__MODEL__;
const SPEC=__SPEC__;
function predict(row){
  const lr=MODEL.logistic; let z=lr.intercept;
  row.forEach((v,i)=>{ if(Number.isNaN(v)) z+=lr.missing_weight[i]; else z+=(v-lr.median[i])*lr.weight[i]; });
  let t=0;
  for(let node of MODEL.trees){
    while(Array.isArray(node)){
      const [f,th,blankLeft,nanMissing,l,r]=node; let v=row[f];
      if(Number.isNaN(v)&&!nanMissing) v=0;
      node=(Number.isNaN(v)?blankLeft:v<=th)?l:r;
    }
    t+=node;
  }
  const s=x=>1/(1+Math.exp(-x));
  return (s(z)+s(t))/2;
}
function toRow(values){
  return MODEL.names.map(n=>{
    const [key,choice]=n.split("="); const v=values[key];
    if(v===undefined||v==="") return NaN;
    if(choice!==undefined) return v===choice?1:0;
    return Number(v);
  });
}
if(typeof document!=="undefined"){
  const fields=[...SPEC.main,...SPEC.tests];
  for(const part of ["main","tests"]) for(const [key,label,choices] of SPEC[part]){
    const l=document.createElement("label"); const s=document.createElement("span"); s.textContent=label; l.append(s);
    let e;
    if(choices){ e=document.createElement("select"); e.add(new Option("(don't know)",""));
      for(const [v,t] of choices) e.add(new Option(t,v)); }
    else { e=document.createElement("input"); e.type="number"; e.step="any"; }
    e.id=key; l.append(e); document.getElementById(part).append(l);
  }
  const out=document.getElementById("out");
  const line=(text,cls,id)=>{const p=document.createElement("div"); p.textContent=text; if(cls)p.className=cls; if(id)p.id=id; out.append(p);};
  function update(){
    const values={}; for(const [key] of fields) values[key]=document.getElementById(key).value;
    const filled=fields.filter(([k])=>values[k]!=="");
    out.textContent="";
    if(!filled.length){ line("Type something above to get an estimate."); return; }
    const p=predict(toRow(values));
    line(p<0.01?"under 1%":p>0.99?"over 99%":Math.round(p*100)+"%","","big");
    line("estimated chance of being alive after six months. About "+Math.round(p*100)+" in 100 similar patients would be.");
    if(filled.length<8||values.aps==="") line("Rough estimate: much is missing"+(values.aps===""?", including the severity score":"")+".","warn");
    for(const [k,label] of filled){ const r=SPEC.ranges[k];
      if(r&&(Number(values[k])<r[0]||Number(values[k])>r[1])) line("Check '"+label+"': outside what the tool has seen ("+r[0].toFixed(1)+" to "+r[1].toFixed(1)+").","warn"); }
    const effects=filled.map(([k,label])=>[label,p-predict(toRow({...values,[k]:""}))])
      .filter(x=>Math.abs(x[1])>=0.01).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1])).slice(0,6);
    if(effects.length){ line("What moved this number most (compared with leaving that box empty):");
      for(const [label,d] of effects) line((d>0?"raised it by ":"lowered it by ")+Math.round(Math.abs(d)*100)+" points: "+label); }
  }
  document.getElementById("f").addEventListener("input",update);
  document.getElementById("f").addEventListener("reset",()=>setTimeout(update));
  update();
}
</script></body></html>
"""
page = page.replace("__MODEL__", model).replace("__SPEC__", json.dumps(spec))
with open(os.path.join(here, "patient_page.html"), "w") as f:
    f.write(page)
