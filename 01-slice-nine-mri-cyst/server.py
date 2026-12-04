"""The Reading Room: tiny local server for the live experiment dashboard.

Serves site/index.html and one JSON endpoint, /api/state, which it rebuilds on every
request from the agents' own feed files and the orchestrator's state file.
Binds to 127.0.0.1 only.
"""
import base64
import json
import os
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.join(ROOT, "site")
RUNS = os.path.join(ROOT, "runs")
STATE = os.path.join(SITE, "state")
PORT = int(os.environ.get("PORT", "8765"))

IMG = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".gif": "image/gif"}
STATIC = dict(IMG)
STATIC.update({".html": "text/html; charset=utf-8", ".css": "text/css", ".js": "text/javascript", ".svg": "image/svg+xml"})
PRIVATE = {"photo.png", "photo1.png", "photo2.png", "say.py", "BRIEF.md"}


def load(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def unb64(s):
    try:
        return base64.b64decode(s).decode("utf-8")
    except Exception:
        return ""


def read_feed(folder, limit=120):
    out = []
    try:
        with open(os.path.join(folder, "feed.jsonl"), encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    o = json.loads(line)
                    out.append({"t": float(o.get("t", 0)), "kind": str(o.get("kind", "note")), "msg": str(o.get("msg", ""))[:700]})
                except Exception:
                    pass
    except OSError:
        pass
    return out[-limit:]


def scan_folder(agent_id, folder, limit=48):
    images, newest = [], 0.0
    for base, _dirs, files in os.walk(folder):
        for name in files:
            if name in PRIVATE:
                continue
            path = os.path.join(base, name)
            try:
                mtime = os.path.getmtime(path)
            except OSError:
                continue
            newest = max(newest, mtime)
            if os.path.splitext(name)[1].lower() in IMG:
                rel = os.path.relpath(path, folder).replace("\\", "/")
                images.append({"src": "/files/%s/%s?v=%d" % (agent_id, urllib.parse.quote(rel), int(mtime)), "name": name, "t": mtime})
    images.sort(key=lambda x: -x["t"])
    return images[:limit], newest, len(images)


def build_state():
    roster = load(os.path.join(STATE, "roster.json"), {"arms": [], "agents": []})
    orch = load(os.path.join(STATE, "orchestrator.json"), {})
    now = time.time()
    agents = []
    for a in roster.get("agents", []):
        folder = os.path.join(RUNS, a["id"])
        feed = read_feed(folder)
        images, newest, n_images = scan_folder(a["id"], folder)
        o = (orch.get("agents") or {}).get(a["id"], {})
        launched = bool(o.get("launched"))
        last = max(newest, feed[-1]["t"] if feed else 0.0, float(o.get("launched_at") or 0))
        if o.get("failed"):
            status = "tripped"
        elif o.get("finished") or (feed and feed[-1]["kind"] == "done"):
            status = "done"
        elif not launched:
            status = "napping"
        elif now - last < 150:
            status = "working"
        else:
            status = "quiet"
        item = dict(a)
        item.update({
            "status": status,
            "launched_at": o.get("launched_at"),
            "finished_at": o.get("finished_at"),
            "last_activity": last,
            "feed": feed,
            "notes": len(feed),
            "images": images,
            "image_count": n_images,
            "summary": o.get("summary", ""),
        })
        agents.append(item)
    arms = [{"id": x["id"], "name": unb64(x.get("n", "")), "hint": unb64(x.get("h", "")), "round": x.get("r", 1)} for x in roster.get("arms", [])]
    return {
        "now": now,
        "phase": orch.get("phase", "setup"),
        "started_at": orch.get("started_at"),
        "headline": orch.get("headline", ""),
        "notes": (orch.get("notes") or [])[-40:],
        "answers": orch.get("answers") or {},
        "own": orch.get("own") or None,
        "verdict": orch.get("verdict"),
        "round2": orch.get("round2"),
        "arms": arms,
        "agents": agents,
    }


def safe_join(base, rel):
    path = os.path.realpath(os.path.join(base, rel))
    base = os.path.realpath(base)
    if path == base or path.startswith(base + os.sep):
        return path
    return None


class Handler(BaseHTTPRequestHandler):
    server_version = "ReadingRoom/1"

    def log_message(self, *args):
        pass

    def send_bytes(self, body, ctype, cache="no-store", code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionError):
            pass

    def send_file(self, path, table, cache):
        ext = os.path.splitext(path)[1].lower()
        if not path or ext not in table or not os.path.isfile(path):
            return self.send_bytes(b"not found", "text/plain", code=404)
        with open(path, "rb") as f:
            self.send_bytes(f.read(), table[ext], cache)

    def do_GET(self):
        path = urllib.parse.unquote(urllib.parse.urlparse(self.path).path)
        if path == "/api/state":
            body = json.dumps(build_state(), ensure_ascii=False).encode("utf-8")
            return self.send_bytes(body, "application/json; charset=utf-8")
        if path.startswith("/files/"):
            parts = path[len("/files/"):].split("/", 1)
            if len(parts) != 2 or os.path.basename(parts[1]) in PRIVATE:
                return self.send_bytes(b"not found", "text/plain", code=404)
            folder = safe_join(RUNS, parts[0])
            target = safe_join(folder, parts[1]) if folder else None
            return self.send_file(target, IMG, "max-age=600")
        rel = "index.html" if path in ("", "/") else path.lstrip("/")
        if rel.startswith("state/"):
            return self.send_bytes(b"not found", "text/plain", code=404)
        return self.send_file(safe_join(SITE, rel), STATIC, "no-store")


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print("The Reading Room is live at http://localhost:%d" % PORT, flush=True)
    srv.serve_forever()
