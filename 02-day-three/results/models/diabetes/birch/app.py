"""Simple page to type in one patient and see the chance of return within 30 days.

Run:  python3 app.py   then open  http://127.0.0.1:8000  in a browser.
Uses only the files in this folder (model.txt, vocab.json, predict.py).
"""
import html
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs

import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import predict as P

HERE = os.path.dirname(os.path.abspath(__file__))
import json
with open(os.path.join(HERE, 'vocab.json')) as fh:
    VOCAB = json.load(fh)
BOOSTER = lgb.Booster(model_file=os.path.join(HERE, 'model.txt'))

# (field name, label, kind, options or None)
FIELDS = [
    ('age', 'Age (years, e.g. 65)', 'num', None),
    ('gender', 'Gender', 'sel', ['Female', 'Male']),
    ('race', 'Race', 'sel', ['Caucasian', 'AfricanAmerican', 'Hispanic', 'Asian', 'Other']),
    ('time_in_hospital', 'Days in hospital', 'num', None),
    ('num_medications', 'Number of medications given', 'num', None),
    ('num_lab_procedures', 'Number of lab tests', 'num', None),
    ('num_procedures', 'Number of procedures (not lab tests)', 'num', None),
    ('number_diagnoses', 'Number of diagnoses', 'num', None),
    ('number_inpatient', 'Hospital stays in the last year', 'num', None),
    ('number_emergency', 'Emergency visits in the last year', 'num', None),
    ('number_outpatient', 'Outpatient visits in the last year', 'num', None),
    ('diag_1', 'Main diagnosis code (ICD-9, e.g. 428)', 'text', None),
    ('admission_type_id', 'How admitted', 'sel', ['1', '2', '3', '4', '5', '6', '7', '8']),
    ('admission_source_id', 'Where admitted from', 'sel', ['1', '2', '4', '7', '9', '17']),
    ('discharge_disposition_id', 'Discharged to', 'sel', ['1', '2', '3', '5', '6', '11', '13', '14', '18', '22']),
    ('A1Cresult', 'HbA1c test result', 'sel', ['None', 'Norm', '>7', '>8']),
    ('max_glu_serum', 'Glucose test result', 'sel', ['None', 'Norm', '>200', '>300']),
    ('insulin', 'Insulin', 'sel', ['No', 'Steady', 'Up', 'Down']),
    ('change', 'Diabetes medicine changed this stay', 'sel', ['No', 'Ch']),
    ('diabetesMed', 'Any diabetes medicine given', 'sel', ['Yes', 'No']),
]
DEFAULTS = {'gender': 'Female', 'race': 'Caucasian'}


def page(values=None, result=None, error=None):
    values = values or {}
    rows = []
    for name, label, kind, opts in FIELDS:
        cur = values.get(name, DEFAULTS.get(name, ''))
        if kind == 'sel':
            options = ['<option value="">(unknown)</option>'] + [
                f'<option value="{html.escape(o)}"{" selected" if o == cur else ""}>{html.escape(o)}</option>'
                for o in opts]
            field = f'<select name="{name}">{"".join(options)}</select>'
        else:
            field = f'<input name="{name}" value="{html.escape(cur)}">'
        rows.append(f'<label>{html.escape(label)}<br>{field}</label>')
    out = ['<!doctype html><html><head><meta charset="utf-8"><title>30-day return chance</title>',
           '<style>body{font-family:sans-serif;max-width:640px;margin:2em auto;padding:0 1em}',
           'label{display:block;margin:.6em 0}input,select{width:100%;padding:.3em;font-size:1em}',
           'button{padding:.6em 1.4em;font-size:1em;margin-top:1em}',
           '.res{font-size:1.4em;margin:1em 0;padding:.8em;background:#eef6ff;border-radius:6px}',
           '.note{color:#555;font-size:.9em}</style></head><body>',
           '<h1>Chance of return to hospital within 30 days</h1>',
           '<p class="note">Fill in what you know. Leave a box blank or choose "(unknown)" if you do not know it. '
           'This is an estimate to support a decision, not a diagnosis.</p>',
           '<form method="post" action="/">', *rows,
           '<button type="submit">Calculate</button></form>']
    if error:
        out.append(f'<p style="color:#b00">{html.escape(error)}</p>')
    if result is not None:
        out.append(f'<div class="res">Estimated chance of return within 30 days: <b>{result:.1%}</b>'
                   f'<br><span class="note">Average across patients in the data is about 9%. '
                   f'The model is only moderately accurate (see report.md).</span></div>')
    out.append('</form></body></html>')
    return ''.join(out)


def score(values):
    row = {c: '' for c in P.ALL_INPUT_COLS}
    for name, _, _, _ in FIELDS:
        row[name] = str(values.get(name, '')).strip()
    raw = pd.DataFrame([row], columns=P.ALL_INPUT_COLS)
    feats = P.build_features(raw, VOCAB)[BOOSTER.feature_name()]
    return float(np.clip(BOOSTER.predict(feats, num_threads=1)[0], 0, 1))


class Handler(BaseHTTPRequestHandler):
    def _send(self, body):
        data = body.encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(page())

    def do_POST(self):
        length = int(self.headers.get('Content-Length', 0))
        form = parse_qs(self.rfile.read(length).decode('utf-8'), keep_blank_values=True)
        values = {k: v[0] for k, v in form.items()}
        try:
            for name in ('age', 'time_in_hospital', 'num_medications', 'num_lab_procedures',
                         'num_procedures', 'number_diagnoses', 'number_inpatient',
                         'number_emergency', 'number_outpatient'):
                v = values.get(name, '').strip()
                if v:
                    float(v)
            self._send(page(values, result=score(values)))
        except ValueError:
            self._send(page(values, error='Please type numbers only in the number boxes.'))

    def log_message(self, *args):
        pass


if __name__ == '__main__':
    port = 8000
    print(f'Open http://127.0.0.1:{port} in your browser. Press Ctrl+C to stop.')
    HTTPServer(('127.0.0.1', port), Handler).serve_forever()
