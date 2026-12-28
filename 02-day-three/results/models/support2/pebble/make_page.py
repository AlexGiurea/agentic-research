"""Builds patient_form.html (works offline) from model.json:  python3 make_page.py"""
import json

import lightgbm as lgb

from features import CATEGORIES, CLASS_OF, NUMERIC

# (column, label, hint)
MAIN = [
    ("age", "Age (years)", ""), ("dzgroup", "Main illness", ""), ("ca", "Cancer", "none, yes, or spread (metastatic)"),
    ("aps", "Sickness score (APS III)", "from the medical team; higher = sicker; most are 23 to 49"),
    ("scoma", "Coma score (0 to 100)", "0 = not in a coma; higher = deeper"),
    ("adlsc", "Daily activities needing help (0 to 7)", "0 = fully independent"),
    ("dnr", "Do-not-resuscitate order (by day 3)", ""),
    ("dnrday", "Study day the order was written", "only if there is an order; negative = before joining"),
    ("num.co", "Number of other illnesses", "0 to 9"), ("hday", "Day in hospital when joining the study", "1 = first day"),
]
MORE = [
    ("sex", "Sex", ""), ("race", "Race", ""), ("income", "Yearly income", ""), ("edu", "Years of schooling", ""),
    ("diabetes", "Diabetes (1 = yes, 0 = no)", ""), ("dementia", "Dementia (1 = yes, 0 = no)", ""),
    ("adlp", "Daily activities, patient's answer (0 to 7)", ""), ("adls", "Daily activities, family's answer (0 to 7)", ""),
    ("meanbp", "Mean blood pressure", "day 3"), ("hrt", "Heart rate", "day 3"), ("resp", "Breathing rate", "day 3"),
    ("temp", "Temperature (Celsius)", "day 3"), ("wblc", "White blood cell count (thousands)", "day 3"),
    ("pafi", "Oxygen ratio (PaO2/FiO2)", "day 3"), ("alb", "Albumin", "day 3"), ("bili", "Bilirubin", "day 3"),
    ("crea", "Creatinine", "day 3"), ("sod", "Sodium", "day 3"), ("ph", "Blood pH", "day 3"),
    ("glucose", "Glucose", "day 3"), ("bun", "BUN", "day 3"), ("urine", "Urine output (mL)", "day 3"),
]
assert {c for c, _, _ in MAIN + MORE} == set(NUMERIC) | (set(CATEGORIES) - {"dzclass"})


def field(c, label, hint):
    if c in CATEGORIES:
        control = f'<select id="{c}"><option value="">(not known)</option>' + "".join(
            f'<option>{v.replace(">", "&gt;")}</option>' for v in CATEGORIES[c]) + "</select>"
    else:
        control = f'<input id="{c}" type="number" step="any">'
    return f'<label>{label}<small>{hint}</small>{control}</label>'


with open("model.json") as f:
    model = json.load(f)
model["trees"] = [t["tree_structure"] for t in lgb.Booster(model_str=model.pop("lightgbm")).dump_model()["tree_info"]]
data = json.dumps({"model": model, "numeric": NUMERIC, "categories": CATEGORIES, "classOf": CLASS_OF})

SCRIPT = r"""
function predict(row) {
  const M = D.model, v = {};
  for (const c of D.numeric) {
    const s = row[c]; v[c] = (s === undefined || s === null || String(s).trim() === "") ? NaN : Number(s);
  }
  for (const [c, levels] of Object.entries(D.categories)) {
    let s = String(row[c] || "").trim().toLowerCase();
    if (c === "dzclass" && !s) s = D.classOf[String(row.dzgroup || "").trim().toLowerCase()] || "";
    const known = levels.some(l => l.toLowerCase() === s);
    for (const l of levels) v[c + "=" + l] = known ? (l.toLowerCase() === s ? 1 : 0) : M.fill[c + "=" + l];
  }
  const X = M.columns.map(c => (Number.isNaN(v[c]) && c in M.fill) ? M.fill[c] : v[c]);
  const L = M.logistic;
  const A = X.map((x, i) => Number.isNaN(x) ? L.median[i] : x).concat(L.indicator.map(i => Number.isNaN(X[i]) ? 1 : 0));
  let z = L.intercept;
  A.forEach((a, i) => z += (a - L.mean[i]) / L.scale[i] * L.coef[i]);
  let g = 0;
  for (let t of M.trees) {
    while (t.leaf_value === undefined) {
      let x = X[t.split_feature], left;
      if (Number.isNaN(x) && t.missing_type !== "NaN") x = 0;
      if ((t.missing_type === "NaN" && Number.isNaN(x)) || (t.missing_type === "Zero" && Math.abs(x) <= 1e-35)) left = t.default_left;
      else left = x <= t.threshold;
      t = left ? t.left_child : t.right_child;
    }
    g += t.leaf_value;
  }
  return (1 / (1 + Math.exp(-z)) + 1 / (1 + Math.exp(-g))) / 2;
}
"""

UI = r"""
const form = document.getElementById("f"), out = document.getElementById("out");
function update() {
  const row = {};
  for (const e of form.querySelectorAll("input,select")) row[e.id] = e.value;
  if (!Object.values(row).some(x => x !== "")) { out.textContent = "Type in a patient to see the chance."; return; }
  const pct = Math.round(100 * predict(row));
  const text = pct < 1 ? "under 1%" : pct > 99 ? "over 99%" : "about " + pct + "%";
  const missing = [["age", "age"], ["dzgroup", "main illness"], ["aps", "sickness score"], ["ca", "cancer"], ["scoma", "coma score"], ["adlsc", "daily activities"]]
    .filter(m => row[m[0]] === "").map(m => m[1]);
  out.innerHTML = "<b>" + text + "</b> chance of being alive after six months" +
    (missing.length ? "<div class='warn'>Less reliable: still missing " + missing.join(", ") + ".</div>" : "");
}
form.addEventListener("input", update);
form.addEventListener("reset", () => setTimeout(update));
update();
"""

page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Six-month survival estimate</title><style>
body{{font-family:system-ui,sans-serif;max-width:760px;margin:0 auto;padding:16px;line-height:1.4}}
#out{{position:sticky;top:0;background:#eef3fb;color:#111;padding:14px;border-radius:8px;font-size:1.15rem}}
#out b{{font-size:1.8rem}} .warn{{color:#8a4b00;font-size:.95rem}}
.g{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;margin:14px 0}}
label{{display:flex;flex-direction:column}} small{{color:#666;min-height:1.2em}}
input,select{{font-size:1rem;padding:6px;margin-top:auto}} summary{{cursor:pointer}}
</style></head><body>
<h1>Six-month survival estimate</h1>
<p>For very ill hospital patients, using what is known by day 3. This is an estimate from past patients
(followed up to 1994), not a verdict about one person. Do not use it alone to decide about care.
Leave a box empty if you do not know it. Nothing you type leaves this computer.</p>
<div id="out" aria-live="polite"></div>
<form id="f" autocomplete="off">
<div class="g">{"".join(field(*x) for x in MAIN)}</div>
<details><summary>More details (test results and background)</summary><div class="g">{"".join(field(*x) for x in MORE)}</div></details>
<p><button type="reset">Clear for next patient</button></p>
</form>
<script>
const D = {data};
{SCRIPT}
{UI}
</script></body></html>
"""
with open("patient_form.html", "w") as f:
    f.write(page)
print("saved patient_form.html")
