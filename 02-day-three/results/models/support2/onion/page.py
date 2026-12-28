#!/usr/bin/env python3
"""Simple local page: type in one patient, get the chance of being alive after 6 months.

Run:  python3 page.py     then open  http://127.0.0.1:8000  in a web browser.
Leave any box empty if you do not know the value.
Stop with Ctrl+C.
"""
import html
import os
import pickle
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import predict as P  # noqa: E402

with open(os.path.join(HERE, "model.pkl"), "rb") as f:
    BUNDLE = pickle.load(f)

LABELS = {
    "age": "Age (years)", "num.co": "Number of other illnesses", "edu": "Years of education",
    "scoma": "Coma score (0-100)", "aps": "APS III severity score", "hday": "Day in hospital at study entry",
    "dnrday": "Days to DNR order (negative = before study)", "meanbp": "Mean blood pressure (day 3)",
    "wblc": "White blood cells (day 3)", "hrt": "Heart rate (day 3)", "resp": "Respiration rate (day 3)",
    "temp": "Temperature, Celsius (day 3)", "pafi": "PaO2/FiO2 ratio (day 3)", "alb": "Albumin (day 3)",
    "bili": "Bilirubin (day 3)", "crea": "Creatinine (day 3)", "sod": "Sodium (day 3)",
    "ph": "Blood pH (day 3)", "glucose": "Glucose (day 3)", "bun": "BUN (day 3)",
    "urine": "Urine output (day 3)", "adlp": "Patient's daily-living ability (day 3)",
    "adls": "Surrogate's daily-living rating (day 3)", "adlsc": "Daily-living rating, calibrated (day 3)",
    "diabetes": "Diabetes", "dementia": "Dementia",
}
CAT_LABELS = {"sex": "Sex", "dzgroup": "Main diagnosis group", "income": "Income",
              "race": "Race", "ca": "Cancer status", "dnr": "Do-not-resuscitate order"}
BIN_OPTIONS = ["", "0", "1"]


def form_html(result=None, values=None):
    values = values or {}
    rows = []
    for c in P.CAT_LEVELS:
        opts = ['<option value="">(unknown)</option>'] + [
            f'<option value="{html.escape(l)}"{" selected" if values.get(c) == l else ""}>{html.escape(l)}</option>'
            for l in P.CAT_LEVELS[c]]
        rows.append(f'<label>{CAT_LABELS[c]}<select name="{c}">{"".join(opts)}</select></label>')
    for c in P.BIN_COLS:
        opts = "".join(f'<option value="{o}"{" selected" if values.get(c) == o else ""}>'
                       f'{"(unknown)" if o == "" else ("yes" if o == "1" else "no")}</option>' for o in BIN_OPTIONS)
        rows.append(f'<label>{LABELS[c]}<select name="{c}">{opts}</select></label>')
    for c in P.NUM_COLS:
        rows.append(f'<label>{LABELS[c]}<input name="{c}" type="text" '
                    f'value="{html.escape(values.get(c, ""))}"></label>')
    out = ["<!doctype html><html><head><meta charset='utf-8'><title>Six-month survival estimate</title>",
           "<style>body{font-family:sans-serif;max-width:760px;margin:24px auto;padding:0 12px}"
           "label{display:block;margin:6px 0}input,select{width:220px;margin-left:8px}"
           ".res{font-size:1.4em;padding:12px;background:#eef6ff;border-radius:6px;margin:16px 0}"
           ".warn{color:#7a4b00;font-size:0.9em}</style></head><body>",
           "<h2>Chance a patient is still alive after 6 months</h2>",
           "<p class='warn'>Based on a study of about 4,900 seriously ill hospital patients. "
           "It is an estimate for planning and discussion, not a decision on its own. "
           "Leave any box empty if the value is not known.</p>"]
    if result is not None:
        out.append(f"<div class='res'>Estimated chance alive after 6 months: <b>{result:.0%}</b></div>")
    out.append("<form method='post' action='/'>")
    out.extend(rows)
    out.append("<p><button type='submit'>Calculate</button></p></form></body></html>")
    return "".join(out)


class Handler(BaseHTTPRequestHandler):
    def _send(self, body):
        data = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(form_html())

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        fields = parse_qs(self.rfile.read(length).decode("utf-8"), keep_blank_values=True)
        values = {k: v[0] for k, v in fields.items()}
        values = {k: (v.strip() if isinstance(v, str) else v) for k, v in values.items()}
        row = pd.DataFrame([{c: (values.get(c) or None) for c in
                             list(P.NUM_COLS) + list(P.BIN_COLS) + list(P.CAT_LEVELS)}], dtype=object)
        p = float(P.predict_frame(row, BUNDLE)[0])
        self._send(form_html(result=p, values=values))

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    server = HTTPServer(("127.0.0.1", 8000), Handler)
    print("Open http://127.0.0.1:8000 in your web browser. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
