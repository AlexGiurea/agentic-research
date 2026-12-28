"""Puts model.json inside page_template.html to make page.html (opens in any web browser)."""
import json
import os

import pandas as pd

from features import CATS, NUM

here = os.path.dirname(os.path.abspath(__file__))
read = lambda name: open(os.path.join(here, name), encoding="utf-8").read()
d = pd.read_csv(os.path.join(here, "patients.csv"))
rng = {c: [round(float(d[c].min()), 2), round(float(d[c].max()), 2)] for c in NUM}
typical = {c: round(float(d[c].median()), 1) for c in NUM if c not in ("dnrday",)}
typical.update({c: d[c].mode()[0] for c in CATS if c != "dzclass"})
for c in ("diabetes", "dementia", "num.co", "hday", "scoma"):
    typical[c] = int(typical[c])
page = read("page_template.html")
for tag, value in (("MODEL", read("model.json")), ("NUM", json.dumps(NUM)), ("CATS", json.dumps(CATS)),
                   ("RANGE", json.dumps(rng)), ("TYPICAL", json.dumps(typical))):
    page = page.replace(f"/*{tag}*/null", value)
with open(os.path.join(here, "page.html"), "w", encoding="utf-8") as f:
    f.write(page)
