"""Orchestrator's control panel for the dashboard state file.

  python orch.py phase readers
  python orch.py headline "Twelve readers are studying the photo."
  python orch.py launch <id> [<id> ...]
  python orch.py finish <id> "one-line summary"
  python orch.py fail <id> "what happened"
  python orch.py note "something the orchestrator did"
  python orch.py answer <arm> "the team's final answer in plain words"
  python orch.py mergefile <file.json>      (deep-merges a JSON object into the state)
"""
import json
import os
import sys
import time

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "site", "state", "orchestrator.json")


def load():
    try:
        with open(PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save(o):
    tmp = PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(o, f, ensure_ascii=False, indent=1)
    os.replace(tmp, PATH)


def merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            merge(a[k], v)
        else:
            a[k] = v


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cmd, args = sys.argv[1], sys.argv[2:]
    o = load()
    o.setdefault("agents", {})
    o.setdefault("notes", [])
    o.setdefault("answers", {})
    now = time.time()
    if cmd == "phase":
        o["phase"] = args[0]
        if args[0] != "setup" and not o.get("started_at"):
            o["started_at"] = now
    elif cmd == "headline":
        o["headline"] = args[0]
    elif cmd == "launch":
        for i in args:
            o["agents"].setdefault(i, {}).update({"launched": True, "launched_at": now})
    elif cmd == "finish":
        o["agents"].setdefault(args[0], {}).update({"finished": True, "finished_at": now, "summary": args[1] if len(args) > 1 else ""})
    elif cmd == "fail":
        o["agents"].setdefault(args[0], {}).update({"failed": True, "finished_at": now, "summary": args[1] if len(args) > 1 else ""})
    elif cmd == "note":
        o["notes"].append({"t": now, "msg": args[0]})
    elif cmd == "answer":
        o["answers"][args[0]] = {"t": now, "text": args[1]}
    elif cmd == "mergefile":
        with open(args[0], encoding="utf-8") as f:
            merge(o, json.load(f))
    else:
        print(__doc__)
        return
    save(o)
    print("ok")


main()
