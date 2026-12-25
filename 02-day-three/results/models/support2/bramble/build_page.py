"""Writes page.html (works offline, model included). Run after train.py."""
import json
M = open("model.json").read()
HTML = r"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Six-month survival estimate</title>
<style>body{font:16px system-ui,sans-serif;max-width:760px;margin:20px auto;padding:0 14px}label{display:grid;grid-template-columns:1fr 240px;gap:8px;margin:6px 0}
input,select{font:inherit;padding:3px}fieldset{margin:14px 0}button{font:inherit;padding:6px 18px;margin-right:8px}#out{position:sticky;bottom:0;background:#eef;padding:12px;border-radius:8px}#out b{font-size:2em}small{color:#555}</style>
<h1>Chance of being alive in six months</h1>
<p>For seriously ill hospital patients like those in your spreadsheet, using information known around <b>day 3</b> of the stay.
This is a statistical estimate, not medical advice, and must not be the only basis for any decision. Nothing you type leaves this computer.
Leave a box blank if you do not know it; the more you fill in, the better.</p>
<form id="f"></form><p><button type="button" id="clear">Clear</button></p><div id="out" aria-live="polite"></div>
<script>
const M=__MODEL__;
const LOGS=['bili','crea','bun','wblc','pafi','glucose','urine','hday'],DEVS=['meanbp','hrt','resp','temp','sod','ph','wblc'];
const sig=z=>1/(1+Math.exp(-z));
function linear(f){const m=M.linear,g=Object.assign({},f);
 for(const c of LOGS)g['log_'+c]=Number.isNaN(f[c])?NaN:Math.log1p(Math.max(f[c],0));
 for(const c of DEVS)g['dev_'+c]=Math.abs(f[c]-m.dev_center[c]);
 let z=m.intercept;m.names.forEach((n,i)=>{let v;if(n.startsWith('na_'))v=Number.isNaN(g[n.slice(3)])?1:0;else{v=g[n];if(Number.isNaN(v))v=m.fill[i]}
 z+=m.coef[i]*Math.min(6,Math.max(-6,(v-m.mean[i])/m.sd[i]))});return sig(z)}
function trees(f){const x=M.trees.names.map(n=>f[n]);let s=0;for(let node of M.trees.trees){while(!('v' in node)){let v=x[node.f],nan=Number.isNaN(v);
 if(nan&&node.m!=='NaN'){v=0;nan=false}
 if((node.m==='NaN'&&nan)||(node.m==='Zero'&&Math.abs(v)<=1e-35))node=node.d?node.l:node.r;else node=v<=node.t?node.l:node.r}s+=node.v}return sig(s)}
const score=f=>0.5*linear(f)+0.5*trees(f);
const yn=[['0','No'],['1','Yes']];
const SECTIONS=[
['Most important',[['age','Age (years)'],['dzgroup','Main illness group',['ARF/MOSF w/Sepsis','CHF','COPD','Cirrhosis','Colon Cancer','Coma','Lung Cancer','MOSF w/Malig']],
['ca','Cancer',['no','yes','metastatic']],['aps','APS III severity score from day 3 (0-150, higher is sicker)'],['scoma','SUPPORT coma score (0 = not in coma, up to 100)'],
['dnr','"Do not resuscitate" order',[['no dnr','No order'],['dnr before sadm','Yes, from before study entry'],['dnr after sadm','Yes, made after study entry']]],
['dnrday','If made after entry: on which study day? (only day 3 or earlier counts)'],['num.co','Number of other long-term illnesses (0-9)'],['hday','Day of hospital stay when entered into the study (1 = first day)']]],
['Person',[['sex','Sex',['female','male']],['race','Race',['white','black','hispanic','asian','other']],['edu','Years of education'],['income','Yearly income',['under $11k','$11-$25k','$25-$50k','>$50k']],
['diabetes','Diabetes',yn],['dementia','Dementia',yn],['adlp','Daily activities needing help, patient answer (0-7)'],['adls','Daily activities needing help, family answer (0-7)'],['adlsc','Daily activities score, combined (0-7)']]],
['Measurements on day 3',[['meanbp','Mean arterial blood pressure (mmHg)'],['hrt','Heart rate (per minute)'],['resp','Breathing rate (per minute)'],['temp','Temperature (Celsius)'],['pafi','Oxygen ratio PaO2/FiO2'],
['wblc','White blood cells (thousands per microlitre)'],['alb','Albumin (g/dL)'],['bili','Bilirubin (mg/dL)'],['crea','Creatinine (mg/dL)'],['sod','Sodium (mmol/L)'],['ph','Arterial blood pH'],['glucose','Glucose (mg/dL)'],['bun','Blood urea nitrogen (mg/dL)'],['urine','Urine output (mL per day)']]]];
const RANGE={age:[18,101],'num.co':[0,9],edu:[0,31],scoma:[0,100],aps:[1,143],hday:[1,148],meanbp:[0,187],wblc:[0,129],hrt:[0,300],resp:[0,90],temp:[31.7,41.7],pafi:[31,891],alb:[0.5,29],bili:[0.09,55],crea:[0.19,15],sod:[110,181],ph:[6.82,7.78],glucose:[1,1052],bun:[1,300],urine:[0,9000],adlp:[0,7],adls:[0,7],adlsc:[0,7.1],dnrday:[-40,282]};
const form=document.getElementById('f'),out=document.getElementById('out');
for(const [title,fields] of SECTIONS){const fs=document.createElement('fieldset');fs.innerHTML='<legend>'+title+'</legend>';
 for(const [id,text,opts] of fields){const l=document.createElement('label');l.append(text);const e=document.createElement(opts?'select':'input');e.name=id;
  if(opts){e.add(new Option('(blank)',''));for(const o of opts){const [v,t]=Array.isArray(o)?o:[o,o];e.add(new Option(t,v))}}else{e.type='number';e.step='any'}
  l.append(e);fs.append(l)}form.append(fs)}
function features(r){const num=v=>v===undefined||v===''?NaN:Number(v),f={};
 for(const n of M.trees.names){const k=n.indexOf('=');if(n==='dnr_by_day3')f[n]=(r.dnr==='dnr before sadm'||(r.dnr==='dnr after sadm'&&num(r.dnrday)<=3))?1:0;
  else if(k>0)f[n]=r[n.slice(0,k)]===n.slice(k+1)?1:0;else f[n]=num(r[n])}return f}
function update(){const r={},odd=[];for(const e of form.elements){r[e.name]=e.value;const g=RANGE[e.name];
  if(g&&e.value!==''&&(+e.value<g[0]||+e.value>g[1]))odd.push(e.parentNode.firstChild.textContent)}
 const missing=[['age','age'],['dzgroup','main illness group'],['ca','cancer'],['aps','APS severity score']].filter(a=>!r[a[0]]).map(a=>a[1]);
 if(missing.length){out.innerHTML='Please fill in: '+missing.join(', ')+'.'+(missing.length===1&&missing[0]==='APS severity score'?' <button type="button" id="anyway">I do not have it, estimate anyway</button>':'');
  const b=document.getElementById('anyway');if(b)b.onclick=()=>show(r,odd,true);return}show(r,odd,false)}
function show(r,odd,noaps){const p=score(features(r));
 out.innerHTML='Estimated chance of being alive in six months: <b>'+(p<0.01?'under 1':p>0.99?'over 99':Math.round(p*100))+'%</b><br><small>Read it as: of 100 similar patients, about '+Math.round(p*100)+' would be alive after six months. It cannot say which ones.</small>'
 +(noaps?'<br><small>Without the APS score the estimate is noticeably less reliable.</small>':'')+(odd.length?'<br><small style="color:#a00">Outside the values seen in the data, please check: '+odd.join('; ')+'</small>':'')}
form.addEventListener('input',update);document.getElementById('clear').onclick=()=>{form.reset();update()};update();
</script></html>"""
open("page.html", "w").write(HTML.replace("__MODEL__", M))
