"""Builds the PDF: fills in the requests and prints paper.html with headless Chromium. Run figs.py first."""
import json, os, subprocess
H = os.path.dirname(os.path.abspath(__file__)); h = open(H + '/paper.html', encoding='utf-8').read()
for k, v in json.load(open(H + '/../code/requests.json', encoding='utf-8')).items(): h = h.replace(f'%%{k}%%', v)
assert '%%' not in h
open(H + '/_paper.html', 'w', encoding='utf-8').write(h)
subprocess.run([os.environ.get('CHROME', '/opt/pw-browsers/chromium'), '--headless', '--no-sandbox', '--no-pdf-header-footer', '--print-to-pdf=' + H + '/Can_You_Trust_a_Medical_Model_an_AI_Built_for_You.pdf', 'file://' + H + '/_paper.html'], check=True, capture_output=True)
