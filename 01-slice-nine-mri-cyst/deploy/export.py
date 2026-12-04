"""Freeze the live dashboard into a static site: state.json + downsized images + translation chunks."""
import json, os, sys, urllib.parse, shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import server
from PIL import Image
OUT = os.path.dirname(os.path.abspath(__file__))
s = server.build_state()
PER = 14
total = 0
for a in s["agents"]:
    keep = []
    for i, im in enumerate(a["images"][:PER]):
        rel = urllib.parse.unquote(im["src"].split("/", 3)[3].split("?")[0])
        src = os.path.join(server.RUNS, a["id"], rel)
        d = os.path.join(OUT, "files", a["id"]); os.makedirs(d, exist_ok=True)
        dst = os.path.join(d, "%02d.jpg" % i)
        try:
            img = Image.open(src).convert("RGB"); img.thumbnail((1000, 1000)); img.save(dst, "JPEG", quality=76, optimize=True)
        except Exception as e:
            print("skip", src, e); continue
        total += os.path.getsize(dst)
        keep.append({"src": "files/%s/%02d.jpg" % (a["id"], i), "name": im["name"], "t": im["t"]})
    a["images"] = keep
for f in os.listdir(os.path.join(server.SITE, "reveal")):
    shutil.copyfile(os.path.join(server.SITE, "reveal", f), os.path.join(OUT, "reveal", f))
def fix(o):
    if isinstance(o, dict):
        return {k: (v.lstrip("/") if k in ("image", "src") and isinstance(v, str) else fix(v)) for k, v in o.items()}
    if isinstance(o, list):
        return [fix(x) for x in o]
    return o
s = fix(s)
json.dump(s, open(os.path.join(OUT, "state.json"), "w", encoding="utf-8"), ensure_ascii=False)
# strings to translate
SKIP = {"image", "src", "id", "arm", "role", "lane", "kind", "status", "phase", "name_file"}
strings = []
def walk(o, key=None, top=None):
    if isinstance(o, dict):
        for k, v in o.items():
            if k in SKIP: continue
            walk(v, k, top)
    elif isinstance(o, list):
        for x in o: walk(x, key, top)
    elif isinstance(o, str) and o.strip() and not (top == "agents" and key == "name"):
        if top == "images": return
        strings.append(o)
for k in ("headline", "notes", "answers", "own", "verdict", "round2", "arms"):
    walk(s.get(k), k, k)
for a in s["agents"]:
    strings += [a["lane_label"], a["summary"]] + [f["msg"] for f in a["feed"]]
uniq = [x for x in dict.fromkeys(strings) if x.strip()]
json.dump(uniq, open(os.path.join(OUT, "tr", "all_en.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
N = 6; size = sum(len(x) for x in uniq) / N; chunks = [[]]; acc = 0
for i, x in enumerate(uniq):
    if acc > size and len(chunks) < N: chunks.append([]); acc = 0
    chunks[-1].append({"id": i, "en": x}); acc += len(x)
for k, c in enumerate(chunks):
    json.dump(c, open(os.path.join(OUT, "tr", "chunk_%d.en.json" % k), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("images MB", total / 1e6, "strings", len(uniq), "chars", sum(len(x) for x in uniq), [len(c) for c in chunks])
