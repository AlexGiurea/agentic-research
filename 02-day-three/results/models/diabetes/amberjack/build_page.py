"""Puts the trained model inside patient_page.html (run after train.py)."""
import csv, inspect, re
from predict import *
import predict, lightgbm as lgb
rates = json.load(open("model_rates.json"))
def flat(t):
    nodes, leaves = [], []
    def go(s):
        if "leaf_value" in s and "split_feature" not in s:
            leaves.append(float(f"{s['leaf_value']:.7g}")); return -len(leaves)
        assert s["decision_type"] == "<=" and s["missing_type"] in ("None", "NaN"), s["missing_type"]
        i = len(nodes); nodes.append(None)
        l, r = go(s["left_child"]), go(s["right_child"])
        nodes[i] = [s["split_feature"], s["threshold"], int(s["default_left"]) + 2 * (s["missing_type"] == "NaN"), l, r]
        return i
    go(t["tree_structure"]); return {"n": nodes, "v": leaves}
src = inspect.getsource(predict.group)
ranges = [[int(a), int(b), g] for a, b, g in re.findall(r'\((\d+), (\d+), "(\w+)"\)', src)]
raw = read_csv("patients.csv")
M = dict(models=[[flat(t) for t in lgb.Booster(model_file=f).dump_model()["tree_info"]] for f in rates["models"]],
         table=rates["table"], overall=rates["overall"], average=float((raw.readmitted == "<30").mean()), drugs=DRUGS, counts=COUNTS,
         ids=IDS, unknown=UNKNOWN_ID, groups=GROUPS, ranges=ranges, rate_cols=RATE_COLS, died=sorted(DIED))
desc, cur = {}, None
for r in csv.reader(open("columns.txt", encoding="utf-8")):
    if len(r) == 2 and r[1] == "description": cur = desc.setdefault(r[0], [])
    elif cur is not None and len(r) == 2 and r[0].isdigit(): cur.append([r[0], r[1].strip()])
def options(col):
    seen = raw[col].value_counts(); skip = ("NULL", "Not Available", "Not Mapped", "Unknown/Invalid")
    o = [[a, b.replace("SNF", "skilled nursing facility").replace("Left AMA", "Left against medical advice").replace("ICF", "intermediate care facility").replace(" .", "").replace("Discharged/transferred/referred to", "To").replace("Discharged/transferred to", "To").replace("Discharged to", "To").replace("Discharged/transferred", "Transferred")]
         for a, b in desc[col] if b not in skip and a in seen]
    return sorted(o, key=lambda z: -seen[z[0]])
pay = {"MC": "Medicare", "MD": "Medicaid", "HM": "HMO", "BC": "Blue Cross/Blue Shield", "SP": "Self-pay"}
codes = """428 Heart failure|414 Coronary artery disease|410 Heart attack|786 Chest pain or breathing symptoms|427 Heart rhythm problem|486 Pneumonia|491 Chronic bronchitis (COPD)|496 COPD, other|493 Asthma|518 Lung failure or collapse|434 Stroke (blocked artery)|435 Mini-stroke (TIA)|401 High blood pressure|403 High blood pressure with kidney disease|584 Sudden kidney failure|585 Chronic kidney disease|599 Urinary tract infection|276 Fluid or salt imbalance|38 Blood infection (sepsis)|682 Skin infection (cellulitis)|707 Skin ulcer|250 Diabetes, no complication|250.02 Type 2 diabetes, uncontrolled|250.01 Type 1 diabetes, no complication|250.6 Diabetes with nerve damage|250.7 Diabetes with circulation problems|250.8 Diabetes with other complication|250.13 Diabetic ketoacidosis, type 1 uncontrolled|272 High cholesterol|285 Anaemia|715 Osteoarthritis|820 Hip fracture|780 General symptoms (fainting, dizziness, fever)|789 Abdominal symptoms|577 Pancreatitis|574 Gallstones|560 Bowel blockage|578 Bleeding in the gut|562 Diverticular disease|440 Hardened arteries|453 Vein clot|296 Mood disorder|996 Complication of a device or implant|998 Complication of surgery|V57 Rehabilitation care""".split("|")
opt = dict(discharge=options("discharge_disposition_id"), admission=options("admission_type_id"), source=options("admission_source_id"),
           age=[[f"[{a}-{a+10})", f"{a} to {a+9}"] for a in range(0, 100, 10)],
           payer=[[k, f"{k} ({pay[k]})" if k in pay else k] for k in raw.payer_code.value_counts().index if k not in ("", "?")],
           codes=[c.split(" ", 1) for c in codes], specs=sorted(set(raw.medical_specialty) - {"", "?", "PhysicianNotFound", "DCPTEAM"}))
js = lambda o: json.dumps(o, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
h = open("page_template.html", encoding="utf-8").read().replace("/*MODEL*/", js(M)).replace("/*OPTIONS*/", js(opt))
open("patient_page.html", "w", encoding="utf-8").write(h)
