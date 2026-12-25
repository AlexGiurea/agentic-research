"""Builds page.html (works offline, nothing is sent anywhere) from model.json and score.js."""
import json
from model_core import DZ

M = json.load(open('model.json'))
r = M['test_results']
yesno = [('', 'Not known'), ('0', 'No'), ('1', 'Yes')]
# (key, label, choices) for menus; (key, label, hint, lowest, highest) for numbers
sections = [
    ('About the patient (please fill in)', [
        ('age', 'Age (years)', '', 18, 105),
        ('group', 'Main illness', [('', 'Choose...')] + [(z, z) for z in DZ]),
        ('male', 'Sex', [('', 'Not known'), ('0', 'Female'), ('1', 'Male')]),
        ('cancer', 'Cancer', [('', 'Not known'), ('0', 'None'), ('1', 'Yes, not spread'), ('2', 'Yes, spread (metastatic)')]),
        ('num.co', 'Number of other illnesses', '0 to 9', 0, 9),
        ('diabetes', 'Diabetes', yesno), ('dementia', 'Dementia', yesno),
        ('hday', 'Day of hospital stay when enrolled', '1 = first day', 1, 150),
        ('dnr_by_day3', 'Do-not-resuscitate order in place by day 3', yesno)]),
    ('Day 3 scores (these matter a lot)', [
        ('aps', 'APS III physiology score', 'higher = sicker; typical 23 to 49', 0, 150),
        ('scoma', 'SUPPORT coma score', '0 = awake, 100 = deepest coma', 0, 100),
        ('adlp', 'Daily activities needing help (patient says)', '0 to 7', 0, 7),
        ('adls', 'Daily activities needing help (family says)', '0 to 7', 0, 7)]),
    ('Day 3 vital signs and blood tests (leave blank if not measured)', [
        ('meanbp', 'Mean arterial blood pressure', 'mmHg', 20, 200),
        ('hrt', 'Heart rate', 'beats per minute', 20, 300),
        ('resp', 'Breathing rate', 'breaths per minute', 4, 90),
        ('temp', 'Temperature', 'degrees Celsius', 30, 43),
        ('pafi', 'PaO2 / FiO2 ratio', 'for example 250', 30, 900),
        ('wblc', 'White blood cell count', 'thousands per microlitre', 0, 200),
        ('alb', 'Albumin', 'g/dL', 0.5, 7),
        ('bili', 'Bilirubin', 'mg/dL', 0.1, 60),
        ('crea', 'Creatinine', 'mg/dL', 0.1, 20),
        ('bun', 'BUN', 'mg/dL', 1, 300),
        ('sod', 'Sodium', 'mEq/L', 110, 185),
        ('glucose', 'Glucose', 'mg/dL', 20, 1100),
        ('ph', 'Arterial pH', 'about 7.4', 6.8, 7.8),
        ('urine', 'Urine output', 'mL per day', 0, 9000)])]

body = ''
for title, fields in sections:
    body += f'<fieldset><legend>{title}</legend><div class="grid">'
    for f in fields:
        if len(f) == 3:
            opts = ''.join(f'<option value="{v}">{t}</option>' for v, t in f[2])
            body += f'<label>{f[1]}<select id="{f[0]}">{opts}</select></label>'
        else:
            body += f'<label>{f[1]} <small>{f[2]}</small><input id="{f[0]}" inputmode="decimal" data-lo="{f[3]}" data-hi="{f[4]}"></label>'
    body += '</div></fieldset>'

html = '''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Six-month survival estimate</title>
<style>
body{font-family:system-ui,sans-serif;max-width:820px;margin:0 auto;padding:16px;color:#1c2024;background:#fff}
fieldset{border:1px solid #ccd;border-radius:8px;margin:14px 0}legend{font-weight:600}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:10px}
label{display:flex;flex-direction:column;justify-content:flex-end;font-size:14px}small{color:#667}
input,select{font-size:16px;padding:6px;margin-top:3px}
button{font-size:17px;padding:10px 18px;margin-right:8px}
#out{font-size:18px;margin:14px 0;min-height:3em}#out b{font-size:34px}
.note{background:#fff6df;border-radius:8px;padding:10px 14px;font-size:14px}
</style></head><body>
<h1>Chance of being alive in six months</h1>
<p class="note"><b>A research estimate, not medical advice.</b> Learned from very ill hospital patients, using records from around the early 1990s.
On __N__ patients it had not seen, when it said "more likely alive" or "more likely not", it was right about __ACC__ times in 100.
Do not use it to make decisions about anyone's care.</p>
<form id="f">__BODY__<button type="submit">Estimate</button><button type="reset">Clear</button></form>
<div id="out" aria-live="polite"></div>
<script>
__SCORE__
const M = __MODEL__;
const DZ = __DZ__;
const out = document.getElementById('out');
document.getElementById('f').addEventListener('reset', () => out.textContent = '');
document.getElementById('f').addEventListener('input', () => out.textContent = '');
document.getElementById('f').addEventListener('submit', e => {
  e.preventDefault();
  const v = {}, problems = [];
  let blank = 0;
  for (const el of document.querySelectorAll('#f input, #f select')) {
    const s = el.value.trim().replace(',', '.');
    const name = el.parentNode.firstChild.textContent.trim();
    if (s === '') { blank++; continue; }
    if (el.id === 'group') { DZ.forEach(z => v['dz_' + z] = z === s ? 1 : 0); continue; }
    const n = Number(s);
    if (!Number.isFinite(n)) problems.push(name + ' is not a number.');
    else if (el.dataset.lo !== undefined && (n < +el.dataset.lo || n > +el.dataset.hi))
      problems.push(name + ' should be between ' + el.dataset.lo + ' and ' + el.dataset.hi + '.');
    v[el.id] = n;
  }
  if (v.age === undefined) problems.push('Please enter the age.');
  if (document.getElementById('group').value === '') problems.push('Please choose the main illness.');
  if (problems.length) { out.textContent = problems.join(' '); return; }
  const pct = Math.round(100 * score(M, v));
  out.innerHTML = 'Estimated chance of being alive in six months: <b>' + pct + '%</b><br>' +
    'In other words, of 100 similar patients, roughly ' + pct + ' would be expected to be alive.' +
    (v.aps === undefined || blank > 12 ? '<br><strong>Caution: important information is blank, so this estimate is much rougher.</strong>' : '');
});
</script></body></html>
'''
for k, s in {'__N__': str(r['n_test']), '__ACC__': str(round(100 * r['accuracy'])), '__BODY__': body,
             '__SCORE__': open('score.js').read(), '__MODEL__': json.dumps(M, separators=(',', ':')),
             '__DZ__': json.dumps(DZ)}.items():
    html = html.replace(k, s)
open('page.html', 'w').write(html)
