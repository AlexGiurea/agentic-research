"""Puts model.json and the test results into page_template.html, giving the stand-alone patient_page.html."""
import numpy as np, pandas as pd
d = pd.read_csv('patients.csv'); y = (d['d.time'] > 182).astype(int).values; o = np.load('cv_predictions.npy')[0]
rows = []
for a in range(0, 100, 20):
    i = (o >= a / 100) & (o < (a + 20) / 100); rows.append([f'{a}% to {a+20}%', int(round(100 * y[i].mean())), int(i.sum())])
print(rows)
import json
h = open('page_template.html').read().replace('/*MODEL*/', open('model.json').read()).replace('/*CAL*/', json.dumps(rows))
open('patient_page.html', 'w').write(h)
