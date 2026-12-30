#!/usr/bin/env python3
"""External state committer (2026-12-30 rescue): persistence must not
depend on a Render-side GITHUB_TOKEN. Fetches live /weights+/health
from both learners, writes render/state.json + state2.json in the
learner's own load format, monotonic only (never regress steps).
Preserves books_read/feed_seen/teacher offsets from existing state
when the live snapshot does not expose them."""
import json, os, sys, urllib.request
HOSTS = [("https://phase-forge.onrender.com", "render/state.json"),
         ("https://phase-forge-v4h3.onrender.com", "render/state2.json")]
def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "phase-forge-state-committer"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())
changed = False
for base, path in HOSTS:
    try:
        w = fetch(base + "/weights"); h = fetch(base + "/health")
    except Exception as e:
        print(f"{base}: fetch failed {e}"); continue
    old = {}
    if os.path.exists(path):
        try: old = json.load(open(path))
        except Exception: old = {}
    if w["steps"] <= old.get("steps", 0):
        print(f"{base}: live {w['steps']} <= stored {old.get('steps',0)}, skip"); continue
    old_brains = {b.get("seed"): b for b in old.get("brains", [])}
    brains = []
    for b in w["brains"]:
        ob = old_brains.get(b["seed"], {})
        brains.append({"steps": b["steps"], "correct": ob.get("correct", 0),
            "accuracy": ob.get("accuracy", 0), "book": ob.get("book", ""),
            "source": "external-committer", "offset": ob.get("offset", 0),
            "commits": ob.get("commits", 0), "book_id": ob.get("book_id", 0),
            "catalogue_idx": ob.get("catalogue_idx", -1), "seed": b["seed"],
            "updated_unix": w["updated_unix"], "quantum": w["quantum"],
            "dim": w["dim"], "engine": "rust", "w_scale": b["scale"],
            "W_b64": b["w_b64"]})
    teacher = dict(old.get("teacher") or {})
    teacher.update({"items_learned": h.get("teacher_items_learned", teacher.get("items_learned", 0)),
                    "chars_learned": h.get("teacher_chars_learned", teacher.get("chars_learned", 0))})
    teacher.setdefault("dolly_offset", 0); teacher.setdefault("oasst_offset", 0)
    st = {"reservoirs": w["reservoirs"], "steps": w["steps"], "engine": "rust",
          "books_read": old.get("books_read", []), "brains": brains,
          "feed_seen": old.get("feed_seen", []),
          "feed_items_learned": h.get("feed_items_learned", old.get("feed_items_learned", 0)),
          "teacher": teacher}
    json.dump(st, open(path, "w"))
    print(f"{base}: wrote {path} steps={w['steps']} (was {old.get('steps',0)})")
    changed = True
print("changed" if changed else "nochange")
