import os
H=os.path.dirname(os.path.abspath(__file__))
s=open(os.path.join(H,'..','site','index.html'),encoding='utf-8').read()
def rep(a,b,n=1):
    global s
    assert s.count(a)==n,(a[:70],s.count(a)); s=s.replace(a,b)
def ro(a,r,n=1):   # add a Romanian alternative to a static element: a = 'TAG>english</', r = romanian html
    tag,rest=a.split('>',1)
    rep(a,tag+" data-ro='"+r.replace("'","&#39;")+"'>"+rest,n)
# ---- static html ----
ro('<span>THE READING ROOM</span>','SALA DE LECTURĂ')
ro('<span class="eyebrow">A blind experiment · 28 researchers · all Fable 5.2</span>','Un experiment „orb” · 28 de cercetători · toți Fable 5.2')
ro('''<p class="lede">Four teams get <b>the same single photo</b> of an MRI viewer and different amounts of help. Each one has to build its own image tools and say what's wrong with this spine. Only the orchestrator holds the answer key, and it stays outside the room until every team has answered.</p>''','Patru echipe primesc <b>aceeași unică fotografie</b> a unui ecran de RMN și cantități diferite de ajutor. Fiecare cercetător trebuie să-și construiască singur uneltele de imagine și să spună ce nu este în regulă cu această coloană. Doar orchestratorul are cheia de răspuns, iar ea rămâne în afara sălii până când toate echipele au răspuns.')
ro('<span>working</span>','lucrează'); ro('<span>napping</span>','dorm'); ro('<span>finished</span>','au terminat'); ro('<span>notes posted</span>','note scrise'); ro('<span>image crops</span>','decupaje de imagine')
ro('<span class="eyebrow">Right now</span>','Pe scurt')
rep('<span class="eyebrow" data-ro=\'Pe scurt\'>Right now</span>','<span class="eyebrow" data-ro=\'Pe scurt\'>In short</span>')
ro('<h2>The <em>council</em></h2>','<em>Consiliul</em>')
ro("<p>Three readers work alone, a skeptic tries to knock their findings down, and a chair writes the team's one answer. Click anyone to see their notes and the crops they made.</p>",'Trei cititori lucrează singuri, un sceptic încearcă să le dărâme constatările, iar un coordonator scrie răspunsul unic al echipei. Apăsați pe oricare dintre ei ca să-i vedeți notele și decupajele făcute.')
ro('<h2>Live <em>notes</em></h2>','Notele <em>cercetătorilor</em>')
rep('>Live <em>notes</em></h2>','>The researchers\' <em>notes</em></h2>')
ro('<h2>Light <em>table</em></h2>','Masa <em>luminoasă</em>')
ro('<p>The newest crops and enhanced views the researchers have made with their own tools.</p>','Cele mai noi decupaje și imagini prelucrate, făcute de cercetători cu propriile unelte. Apăsați pe o imagine ca s-o măriți.')
rep("<footer><span>Runs locally on this computer. The page refreshes itself every 1.5 seconds from the researchers' own notes.</span><span>A research exercise on one photo of one scan. Not a medical read.</span></footer>",
    "<footer><span data-ro='Înregistrarea unui experiment care a rulat pe 2 decembrie 2026. Notele și imaginile sunt chiar cele scrise de cercetătorii AI; textele au fost traduse din engleză.'>A recording of an experiment that ran on 2 December 2026. The notes and images are the AI researchers' own.</span><span data-ro='Un exercițiu de cercetare pe o fotografie a unui singur RMN. Nu este o interpretare medicală.'>A research exercise on one photo of one scan. Not a medical read.</span></footer>")
rep('<div class="live" id="live"><span class="dot"></span><span id="clock">waiting</span></div>','<div class="live" id="live"><span class="dot"></span><span id="clock"></span></div>\n  <button class="langbtn" id="langbtn" type="button"></button>')
rep('</style>\n</head>','.langbtn{font:600 11px/1 var(--label);letter-spacing:.14em;color:var(--ink);border:1px solid var(--line2);border-radius:999px;padding:8px 12px;background:transparent;cursor:pointer;white-space:nowrap;transition:all .2s}.langbtn:hover{border-color:var(--ink)}.langbtn b{color:var(--phos)}.langbtn i{font-style:normal;opacity:.45}@media (max-width:760px){.langbtn{position:fixed;right:14px;bottom:14px;z-index:60;background:#0d1014;padding:12px 16px;font-size:12.5px;box-shadow:0 6px 24px rgba(0,0,0,.55)}}\n</style>\n</head>')
# ---- js ----
rep("const PHASES=[['setup','Setup'],['readers','Readers'],['skeptics','Skeptics'],['chairs','Chairs'],['grading','Grading'],['verdict','Verdict']];",
"""const LANG=(()=>{const q=new URLSearchParams(location.search).get('lang');let l=q;try{l=l||localStorage.getItem('rr-lang');}catch(e){}return l==='en'?'en':'ro';})();
document.documentElement.lang=LANG;
const EN={R2P:'Round one left a question open: was the first photo simply not enough? Six fresh readers, with no hint at all, now get the second photo, the slice the second doctor looked at. Three see only that photo, three see both.'};
const RO={R2P:'Runda întâi a lăsat o întrebare deschisă: oare prima fotografie pur și simplu nu era de ajuns? Șase cititori noi, fără niciun indiciu, primesc acum a doua fotografie, adică secțiunea la care s-a uitat al doilea medic. Trei văd doar acea fotografie, trei le văd pe amândouă.',
'Readers':'Cititori','Skeptic':'Sceptic','Chair':'Coordonator','Score':'Scor','Round <em>two</em>':'Runda <em>a doua</em>','What these three said':'Ce au spus cei trei',"The team's answer":'Răspunsul echipei',
'finding':'constatare','bottom line':'concluzie','The orchestrator':'Orchestratorul','knows the answer, says nothing':'știe răspunsul, nu spune nimic','knows the answer':'știe răspunsul',
'The verdict':'Verdictul','The answer key':'Cheia de răspuns','Reader · level by level':'Cititor · nivel cu nivel','Reader · image lab':'Cititor · laborator de imagine','Reader · cross-section':'Cititor · secțiune transversală','The whole team':'Toată echipa','Team answer':'Răspunsul echipei','What it means':'Ce înseamnă',
"The orchestrator's own try, knowing the answer":'Încercarea orchestratorului, care știa răspunsul','Round two · the second photo':'Runda a doua · a doua fotografie','Reader one':'Cititorul unu','Reader two':'Cititorul doi','Reader three':'Cititorul trei','All three':'Toți trei','Together':'Împreună',
'What this team was told.':'Ce i s-a spus acestei echipe.','Crops and tools':'Decupaje și unelte','Notes':'Note','Nothing on the table yet.':'Încă nimic pe masă.','The bench':'Banca evaluatorilor','Handed in.':'A predat.','recorded run':'înregistrare','could not load':'nu s-a putut încărca'};
const T=k=>LANG==='ro'?(RO[k]||EN[k]||k):(EN[k]||k);
const PHASES=LANG==='ro'?[['setup','Pregătire'],['readers','Cititori'],['skeptics','Sceptici'],['chairs','Coordonatori'],['grading','Notare'],['verdict','Verdict']]:[['setup','Setup'],['readers','Readers'],['skeptics','Skeptics'],['chairs','Chairs'],['grading','Grading'],['verdict','Verdict']];""")
rep("const WORD={napping:'napping',working:'working',quiet:'thinking',done:'finished',tripped:'tripped'};","const WORD=LANG==='ro'?{napping:'doarme',working:'lucrează',quiet:'se gândește',done:'a terminat',tripped:'s-a împiedicat'}:{napping:'napping',working:'working',quiet:'thinking',done:'finished',tripped:'tripped'};")
rep("""const ROLE={reader:'reads the photo alone',skeptic:'tries to knock every claim down',chair:"writes the team's final answer",grader:'scores answers against the real report'};""","""const ROLE=LANG==='ro'?{reader:'citește singur fotografia',skeptic:'încearcă să dărâme fiecare afirmație',chair:'scrie răspunsul final al echipei',grader:'notează răspunsurile după raportul real'}:{reader:'reads the photo alone',skeptic:'tries to knock every claim down',chair:"writes the team's final answer",grader:'scores answers against the real report'};""")
rep("const SCORE=['missed it','noticed something there','saw a cyst-like spot','called it: a cyst'];","const SCORE=LANG==='ro'?['a ratat','a observat ceva acolo','a văzut o pată ca un chist','a spus-o: chist']:['missed it','noticed something there','saw a cyst-like spot','called it: a cyst'];")
rep("""  const parts=['One','photo','of','an','MRI','screen.','<br>','<em>Can','<em>a','<em>room','<em>of','<em>Fables','<em>find','<em>what\\'s','<em>hiding','<em>in','<em>it?'];""","""  const parts=LANG==='ro'?['O','fotografie','a','unui','ecran','de','RMN.','<br>','<em>Poate','<em>o','<em>sală','<em>plină','<em>de','<em>Fable','<em>să','<em>găsească','<em>ce','<em>se','<em>ascunde','<em>în','<em>ea?']:['One','photo','of','an','MRI','screen.','<br>','<em>Can','<em>a','<em>room','<em>of','<em>Fables','<em>find','<em>what\\'s','<em>hiding','<em>in','<em>it?'];""")
rep("const now=()=>Date.now()/1000+S.skew;","const now=()=>S.state?S.state.now:Date.now()/1000;")
rep("function ago(t){const d=Math.max(0,now()-t);if(d<8)return 'now';if(d<60)return Math.round(d)+' s';if(d<3600)return Math.round(d/60)+' min';return (d/3600).toFixed(1)+' h';}","function ago(t){const st=S.state&&S.state.started_at;return st?'+'+clock(t-st):'';}")
rep("if(a.status==='done')return a.summary||'Handed in.';","if(a.status==='done')return a.summary||T('Handed in.');")
rep("""<i data-k="readers"><b></b>Readers</i>${r2?'':'<i data-k="skeptic"><b></b>Skeptic</i><i data-k="chair"><b></b>Chair</i>'}<i data-k="score"><b></b>Score</i>""","""<i data-k="readers"><b></b>${T('Readers')}</i>${r2?'':`<i data-k="skeptic"><b></b>${T('Skeptic')}</i><i data-k="chair"><b></b>${T('Chair')}</i>`}<i data-k="score"><b></b>${T('Score')}</i>""")
rep("<h2>Round <em>two</em></h2><p>Round one left a question open: was the first photo simply not enough? Six fresh readers, with no hint at all, now get the second photo, the slice the second doctor looked at. Three see only that photo, three see both.</p>","<h2>${T('Round <em>two</em>')}</h2><p>${T('R2P')}</p>")
rep("""const cnt=(a.notes||a.image_count)?`${a.notes} note${a.notes===1?'':'s'} · ${a.image_count} crop${a.image_count===1?'':'s'}`:'';""","""const cnt=(a.notes||a.image_count)?(LANG==='ro'?`${a.notes} ${a.notes===1?'notă':'note'} · ${a.image_count} ${a.image_count===1?'decupaj':'decupaje'}`:`${a.notes} note${a.notes===1?'':'s'} · ${a.image_count} crop${a.image_count===1?'':'s'}`):'';""")
rep("""${arm.round===2?'What these three said':"The team's answer"}""","""${T(arm.round===2?'What these three said':"The team's answer")}""")
rep("$('#clock').textContent=s.started_at?clock(now()-s.started_at)+' elapsed':'getting ready';","$('#clock').textContent=T('recorded run');")
rep("""${n.kind==='finding'?'<span class="tag">finding</span>':n.kind==='done'?'<span class="tag done">bottom line</span>':''}""","""${n.kind==='finding'?'<span class="tag">'+T('finding')+'</span>':n.kind==='done'?'<span class="tag done">'+T('bottom line')+'</span>':''}""")
rep("name:'The orchestrator',arm:'bench',role:'knows the answer, says nothing'","name:T('The orchestrator'),arm:'bench',role:T('knows the answer, says nothing')")
rep("""h+=`<span class="eyebrow">The verdict</span><p class="bigline">${v.headline||''}</p>`;""","""h+=`<span class="eyebrow">${T('The verdict')}</span><p class="bigline">${v.headline||''}</p>`;""")
rep('<span class="eyebrow">The answer key</span>',"<span class=\"eyebrow\">${T('The answer key')}</span>")
rep("<span>Reader · level by level</span><span>Reader · image lab</span><span>Reader · cross-section</span><span>The whole team</span>","<span>${T('Reader · level by level')}</span><span>${T('Reader · image lab')}</span><span>${T('Reader · cross-section')}</span><span>${T('The whole team')}</span>")
rep("<em>Team answer</em>","<em>${T('Team answer')}</em>")
rep('<span class="eyebrow">What it means</span>',"<span class=\"eyebrow\">${T('What it means')}</span>")
rep("""<span class="eyebrow">The orchestrator's own try, knowing the answer</span>""","""<span class="eyebrow">${T("The orchestrator's own try, knowing the answer")}</span>""")
rep("<b>The orchestrator</b><small>knows the answer</small>","<b>${T('The orchestrator')}</b><small>${T('knows the answer')}</small>")
rep('<span class="eyebrow">Round two · the second photo</span>',"<span class=\"eyebrow\">${T('Round two · the second photo')}</span>")
rep("<span>Reader one</span><span>Reader two</span><span>Reader three</span><span>All three</span>","<span>${T('Reader one')}</span><span>${T('Reader two')}</span><span>${T('Reader three')}</span><span>${T('All three')}</span>")
rep("<em>Together</em>","<em>${T('Together')}</em>")
rep("<b>What this team was told.</b>","<b>${T('What this team was told.')}</b>")
rep('<span class="eyebrow">Crops and tools · ${a.image_count}</span>',"<span class=\"eyebrow\">${T('Crops and tools')} · ${a.image_count}</span>")
rep('<span class="eyebrow">Notes · ${a.notes}</span>',"<span class=\"eyebrow\">${T('Notes')} · ${a.notes}</span>")
rep("""'<div class="empty">Nothing on the table yet.</div>'""","""'<div class="empty">'+T('Nothing on the table yet.')+'</div>'""")
rep("${arm?esc(arm.name):'The bench'}","${arm?esc(arm.name):T('The bench')}")
a=s.index('async function tick(){'); b=s.index('/* demo mode')
s=s[:a]+"""async function tick(){
  try{
    const s=DEMO?demo():await (await fetch('state.'+LANG+'.json')).json();
    render(s);
  }catch(err){$('#live').classList.add('off');$('#clock').textContent=T('could not load');}
}
function setupLang(){
  if(LANG==='ro')$$('[data-ro]').forEach(e=>e.innerHTML=e.dataset.ro);
  const b=$('#langbtn');b.innerHTML=LANG==='ro'?'<b>RO</b> <i>/</i> EN':'RO <i>/</i> <b>EN</b>';
  b.title=LANG==='ro'?'Switch to English':'Schimbă în română';
  b.onclick=()=>{const l=LANG==='ro'?'en':'ro';try{localStorage.setItem('rr-lang',l);}catch(e){}const u=new URL(location.href);u.searchParams.set('lang',l);location.href=u.toString();};
}
"""+s[b:]
rep("headline();$('#art').innerHTML=spine();tick();setInterval(tick,DEMO?700:1500);","setupLang();headline();$('#art').innerHTML=spine();tick();if(DEMO)setInterval(tick,700);")
rep('<title>The Reading Room</title>','<title>The Reading Room</title><meta name="robots" content="noindex,nofollow">')
open(os.path.join(H,'index.html'),'w',encoding='utf-8').write(s)
print('ok',len(s))

# language button lives outside the top bar (its backdrop-filter would trap position:fixed)
s=open(os.path.join(H,'index.html'),encoding='utf-8').read()
rep('\n  <button class="langbtn" id="langbtn" type="button"></button>','')
rep('<main class="wrap">','<button class="langbtn" id="langbtn" type="button"></button>\n<main class="wrap">')
rep('.langbtn{font:600 11px/1 var(--label);','.top .wrap{padding-right:128px}.langbtn{position:fixed;top:11px;right:20px;z-index:60;background:#0d1014;font:600 11px/1 var(--label);')
rep('@media (max-width:760px){.langbtn{position:fixed;right:14px;bottom:14px;z-index:60;background:#0d1014;','@media (max-width:760px){.top .wrap{padding-right:0}.langbtn{top:auto;right:14px;bottom:14px;')
open(os.path.join(H,'index.html'),'w',encoding='utf-8').write(s)
