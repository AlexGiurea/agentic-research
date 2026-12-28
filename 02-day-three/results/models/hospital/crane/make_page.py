"""Builds patient_page.html (self-contained, works offline) from model.json."""
import json
m=json.load(open('model.json'))
r=lambda v:[r(x) for x in v] if isinstance(v,list) else float(f'{v:.8g}')
M={k:(r(v) if k not in('names','care_undated') else v) for k,v in m.items()}
html=r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Six-month survival estimate</title>
<style>
:root{--ink:#1d2b33;--mute:#5a6b75;--line:#d5dde1;--bg:#f5f7f8;--acc:#14677d}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.45 system-ui,sans-serif}
main{max-width:1060px;margin:auto;padding:24px 16px 48px}h1{font-size:1.6rem;margin:0 0 4px}p{margin:.4em 0}.mute{color:var(--mute);font-size:.92rem}
.wrap{display:grid;grid-template-columns:1fr 320px;gap:24px;align-items:start;margin-top:16px}
fieldset{border:1px solid var(--line);background:#fff;border-radius:8px;margin:0 0 16px;padding:12px 16px 16px;min-width:0}legend{font-weight:600;padding:0 6px}
.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:12px 16px}label{display:block;font-size:.9rem}
input,select{width:100%;margin-top:3px;padding:8px;font:inherit;border:1px solid #9fb0b8;border-radius:5px;background:#fff;color:inherit}
input:focus,select:focus,button:focus-visible{outline:2px solid var(--acc);outline-offset:1px}.w{color:#9a3412;font-size:.82rem}
aside{position:sticky;top:16px;background:#fff;border:1px solid var(--line);border-radius:8px;padding:16px}
#p{font-size:3.2rem;font-weight:700;line-height:1.1;color:var(--acc)}#bar{height:10px;background:#dfe6e9;border-radius:5px;overflow:hidden;margin:8px 0}#bar i{display:block;height:100%;width:0;background:var(--acc)}
ul{padding-left:18px;margin:.3em 0}button{font:inherit;padding:8px 14px;border:1px solid var(--acc);background:#fff;color:var(--acc);border-radius:5px;cursor:pointer}
@media(max-width:800px){.wrap{grid-template-columns:1fr}aside{position:static;order:-1}}
</style></head><body><main>
<h1>Chance of being alive in six months</h1>
<p class="mute">Fill in what is known at the end of the patient's third day in hospital (the day they came in is day 1). Leave anything unknown empty. Nothing you type leaves this page.</p>
<div class="wrap"><form id="f" autocomplete="off"></form>
<aside aria-live="polite"><div id="p">&ndash;</div><div id="bar"><i></i></div><div id="msg">Enter at least the age and the main problem.</div><div id="why"></div>
<p class="mute">In testing, about 3 out of 4 patients were on the correct side of 50%. This supports a clinician's judgement. It must not decide care on its own.</p>
<button type="button" id="clr">Clear all</button></aside></div></main>
<script>
const M=__MODEL__,LOG=["earlier_stay_days","lactate_d3","crp_d3","troponin_d1"];
const YN=["no","yes"];
const F=[["The patient",[["age","Age (years)"],["sex","Sex",["F","M"]],["main_problem","Main problem",["advanced cancer","heart failure","kidney failure","liver failure","major bleeding","pneumonia","sepsis","stroke"]],["arrival","How they came in",["emergency","other hospital","planned"]],["weight_kg","Weight on arrival (kg)"]]],
["Before this stay",[["lives","Living situation",["with others","alone","care home"]],["walks_unaided","Could walk without help",YN],["long_term_conditions","Number of long-term illnesses"],["home_medicines","Number of regular medicines"],["earlier_stay_days","Days in hospital in the past year"],["falls_last_year","Falls in the past year"]]],
["Day 1",[["pulse_d1","Pulse (per minute)"],["breaths_d1","Breaths per minute"],["troponin_d1","Troponin"]]],
["Day 3",[["pulse_d3","Pulse (per minute)"],["breaths_d3","Breaths per minute"],["upper_pressure_d3","Upper blood pressure"],["oxygen_d3","Oxygen support",["none","nasal tube","mask","high flow"]],["confused_d3","Confused",YN],["fever_days_d1_d3","Days with fever, day 1 to 3"],["lactate_d3","Lactate"],["egfr_d3","Kidney function (eGFR)"],["albumin_d3","Albumin (g/L)"],["haemoglobin_d3","Haemoglobin (g/L)"],["crp_d3","CRP"],["nutrition_score","Dietitian score (0 to 10)"]]],
["Care started by the end of day 3",[["palliative_team","Seen by the palliative care team",YN],["feeding_tube","Feeding tube placed",YN]]]];
const Phi=x=>{let z=Math.abs(x)/Math.SQRT2,t=1/(1+z/2),c=[.17087277,-.82215223,1.48851587,-1.13520398,.27886807,-.18628806,.09678418,.37409196,1.00002368,-1.26551223].reduce((s,a)=>s*t+a,0),r=t*Math.exp(-z*z+c)/2;return x>0?1-r:r};
function solve(A,B){const n=A.length;A=A.map((r,i)=>[...r,...B[i]]);for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(A[j][i])>Math.abs(A[p][i]))p=j;[A[i],A[p]]=[A[p],A[i]];for(let j=0;j<n;j++)if(j!==i){const f=A[j][i]/A[i][i];if(f)for(let k=i;k<A[j].length;k++)A[j][k]-=f*A[i][k]}}return A.map((r,i)=>r.slice(n).map(v=>v/r[i]))}
function vec(v){return M.names.map((n,i)=>{let x;const e=n.indexOf("=");
 if(e>0){const s=v[n.slice(0,e)];x=s?+(s===n.slice(e+1)):NaN}
 else if(n.endsWith("_by_d3")){const s=v[n.slice(0,-6)];x=s?+(s==="yes"):NaN}
 else{const s=v[n];x=s===""||s==null?NaN:+s;if(LOG.includes(n))x=Math.log1p(Math.max(0,x))}
 return isNaN(x)?NaN:Math.min(M.high[i],Math.max(M.low[i],x))})}
function predict(v){const x=vec(v),K=[],U=[];x.forEach((a,i)=>(isNaN(a)?U:K).push(i));const e=x.map((a,i)=>isNaN(a)?0:a-M.mean[i]);let q=0;
 if(U.length){const G=K.length?solve(K.map(i=>K.map(j=>M.cov[i][j])),K.map(i=>U.map(j=>M.cov[i][j]))):[];
  U.forEach((u,b)=>{e[u]=K.reduce((s,k,a)=>s+e[k]*G[a][b],0)});
  U.forEach(u=>U.forEach((w,c)=>{q+=M.coef[u]*M.coef[w]*(M.cov[u][w]-K.reduce((s,k,a)=>s+M.cov[u][k]*G[a][c],0))}))}
 const l=M.intercept+e.reduce((s,a,i)=>s+a*M.coef[i],0);
 return{p:Phi((l-Math.log(182.5))/Math.sqrt(M.sigma**2+Math.max(0,q))),e,x}}
if(typeof document!=="undefined"){
const f=document.getElementById("f"),label={};
const lim=n=>{const i=M.names.indexOf(n),g=LOG.includes(n)?Math.expm1:x=>x;return[g(M.low[i]),g(M.high[i])].map(x=>+x.toFixed(1))};
f.innerHTML=F.map(([t,q])=>`<fieldset><legend>${t}</legend><div class="g">`+q.map(([n,l,o])=>{label[n]=t.startsWith("Day")?`${l}, ${t.toLowerCase()}`:l;return`<label>${l}`+(o?`<select name="${n}"><option value="">not known</option>${o.map(a=>`<option value="${a}">${a==="F"?"female":a==="M"?"male":a}</option>`).join("")}</select>`:`<input name="${n}" type="number" step="any" min="0" inputmode="decimal"><span class="w"></span>`)+`</label>`}).join("")+`</div></fieldset>`).join("");
const $=i=>document.getElementById(i);
const show=n=>{const e=f.elements[n];return e.tagName==="SELECT"?e.selectedOptions[0].text:+e.value};
function go(){const v=Object.fromEntries(new FormData(f));let bad=0;
 f.querySelectorAll("input").forEach(i=>{const[a,b]=lim(i.name),o=i.value!==""&&(+i.value<a||+i.value>b)||i.validity.badInput;i.nextElementSibling.textContent=o?`Please check. The records only go from ${a} to ${b}, so ${+i.value<a?a:b} is used.`:"";if(o)bad++});
 if(!v.age||!v.main_problem){$("p").textContent="\u2013";$("bar").firstChild.style.width=0;$("msg").textContent="Enter at least the age and the main problem.";$("why").innerHTML="";return}
 const r=predict(v),pc=Math.min(99,Math.max(1,Math.round(r.p*100))),miss=F.flatMap(s=>s[1]).filter(q=>!v[q[0]]).length;
 $("p").textContent=pc+"%";$("bar").firstChild.style.width=pc+"%";
 $("msg").textContent=`Of 100 patients like this one, about ${pc} would be expected to be alive after six months.`+(miss?` ${miss} item${miss>1?"s are":" is"} not filled in, which makes the estimate less certain.`:"")+(bad?" Some values are outside the range seen before. Please check them.":"");
 const c={};M.names.forEach((n,i)=>{if(isNaN(r.x[i]))return;const k=n.split("=")[0].replace("_by_d3","");c[k]=(c[k]||0)+r.e[i]*M.coef[i]});
 const s=Object.entries(c).filter(a=>Math.abs(a[1])>.05).sort((a,b)=>b[1]-a[1]),li=a=>"<ul>"+a.map(k=>`<li>${label[k[0]]}: ${show(k[0])}</li>`).join("")+"</ul>",up=s.filter(a=>a[1]>0).slice(0,3),dn=s.filter(a=>a[1]<0).reverse().slice(0,3);
 $("why").innerHTML=(up.length?"<p><b>Raises the estimate</b></p>"+li(up):"")+(dn.length?"<p><b>Lowers the estimate</b></p>"+li(dn):"")+'<p class="mute">Compared with the average patient. These are patterns, not causes.</p>'}
f.addEventListener("input",go);f.addEventListener("submit",e=>e.preventDefault());$("clr").onclick=()=>{f.reset();go()};go()}
</script></body></html>'''
open('patient_page.html','w').write(html.replace('__MODEL__',json.dumps(M)))
