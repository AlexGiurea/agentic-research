#!/usr/bin/env python3
"""Simple local page: type in a patient, get the chance they are alive after 6 months.

Run:  python3 app.py     then open http://127.0.0.1:8000 in a browser.
Only listens on this computer (127.0.0.1).
"""
import html
import os
import pickle
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import predict  # noqa: E402

with open(os.path.join(HERE, "model.pkl"), "rb") as f:
    BUNDLE = pickle.load(f)


def select(key):
    return "select:" + "|".join(predict.CAT_LEVELS[key])


FIELDS = [
    ("age", "Age (years)", "number"),
    ("sex", "Sex", select("sex")),
    ("dzgroup", "Main illness group", select("dzgroup")),
    ("dzclass", "Illness class", select("dzclass")),
    ("num.co", "Number of other conditions", "number"),
    ("scoma", "Coma score (0 = awake, higher = deeper coma)", "number"),
    ("aps", "APS III severity score", "number"),
    ("ca", "Cancer", select("ca")),
    ("dnr", "Do-not-resuscitate order", select("dnr")),
    ("dnrday", "Day DNR was set (blank if none)", "number"),
    ("hday", "Day in hospital at study admission", "number"),
    ("diabetes", "Diabetes (0 = no, 1 = yes)", "number"),
    ("dementia", "Dementia (0 = no, 1 = yes)", "number"),
    ("meanbp", "Mean blood pressure", "number"),
    ("hrt", "Heart rate", "number"),
    ("resp", "Breathing rate", "number"),
    ("temp", "Temperature (C)", "number"),
    ("wblc", "White blood cell count", "number"),
    ("pafi", "Oxygen ratio (PaO2/FiO2)", "number"),
    ("alb", "Albumin", "number"),
    ("bili", "Bilirubin", "number"),
    ("crea", "Creatinine", "number"),
    ("sod", "Sodium", "number"),
    ("ph", "Blood pH", "number"),
    ("glucose", "Glucose", "number"),
    ("bun", "BUN", "number"),
    ("urine", "Urine output", "number"),
    ("adlp", "Daily activities the patient can do (0-7)", "number"),
    ("adls", "Daily activities per family (0-7)", "number"),
    ("adlsc", "Daily activities, calibrated (0-7)", "number"),
    ("edu", "Years of education", "number"),
    ("income", "Income", select("income")),
    ("race", "Race", select("race")),
]


def form_html(result=None, error=None):
    rows = []
    for name, label, kind in FIELDS:
        if kind == "number":
            ctrl = f'<input type="number" step="any" name="{name}">'
        else:
            opts = ['<option value="">(unknown)</option>']
            for v in kind.split(":", 1)[1].split("|"):
                opts.append(f'<option value="{html.escape(v)}">{html.escape(v)}</option>')
            ctrl = f'<select name="{name}">' + "".join(opts) + "</select>"
        rows.append(f"<label>{html.escape(label)}<br>{ctrl}</label>")
    res = ""
    if result is not None:
        res = (f'<div class="result"><h2>Chance alive after 6 months: {result * 100:.0f}%</h2>'
               f'<p>This is an estimate from past patients, not a guarantee. '
               f'Read report.md before relying on it.</p></div>')
    if error:
        res = f'<p style="color:#a00">Could not calculate: {html.escape(error)}</p>'
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>6-month survival estimate</title>
<style>body{{font-family:sans-serif;max-width:760px;margin:2em auto;padding:0 1em}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:10px 20px}}
label{{font-size:14px}} input,select{{width:100%;padding:4px;font-size:14px}}
button{{margin-top:16px;padding:8px 18px;font-size:16px}}
.result{{margin-top:20px;padding:12px;background:#eef6ee;border-radius:6px}}</style></head>
<body><h1>Chance a patient is alive after 6 months</h1>
<p>Type in what is known. Leave a box blank if it is not known.</p>
{res}
<form method="post" action="/"><div class="grid">{''.join(rows)}</div>
<button type="submit">Calculate</button></form></body></html>"""


def predict_one(fields):
    row = {k: (np.nan if v == "" else v) for k, v in fields.items()}
    raw = pd.DataFrame([row], dtype=object)
    X = predict.featurize(raw).reindex(columns=BUNDLE["columns"])
    p_lr = BUNDLE["logreg"].predict_proba(X.values)[:, 1]
    p_gb = BUNDLE["lgb"].predict_proba(X)[:, 1]
    return float(np.clip((p_lr[0] + p_gb[0]) / 2.0, 0, 1))


class Handler(BaseHTTPRequestHandler):
    def _send(self, body, code=200):
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(form_html())

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        form = parse_qs(self.rfile.read(length).decode("utf-8"), keep_blank_values=True)
        fields = {k: v[0].strip() for k, v in form.items()}
        try:
            self._send(form_html(result=predict_one(fields)))
        except Exception as e:
            self._send(form_html(error=str(e)), code=400)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
