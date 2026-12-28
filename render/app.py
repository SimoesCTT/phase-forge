#!/usr/bin/env python3
"""Phase Forge on Render — the phase AI, awake on free compute.

Render (free web service) is the body: while awake it continuously
ingests licence-clean public-domain literature (Project Gutenberg),
learns online (symbol -> phases -> symbol, NLMS readout only, CPU,
no GPU, no backprop), and periodically commits its learned state
back to GitHub (SimoesCTT/phase-forge, render/state.json) — GitHub
is its memory. On wake it reloads that state and resumes.

Honest limits: Render free web services sleep after ~15 min without
traffic, so "continuous" means continuous while awake; the GitHub
Actions heartbeat (hourly) is the always-on fallback learner.
Next-character prediction is not language understanding.

Env: PORT (Render sets), GITHUB_TOKEN (optional, secret; enables
state commits), LEARN_CHUNK, COMMIT_EVERY_SEC.
Stdlib only. No spending, no API keys required to learn.
"""
import base64, hashlib, json, math, os, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ALPHABET = " abcdefghijklmnopqrstuvwxyz0123456789.,;:!?'-()/\n\"_=#*+<>[]{}|&%$@\\`~^"
NSYM = len(ALPHABET)
N = 128            # oscillators
ALPHA = 2.0        # symbol injection strength (bridge winner)
DECAY_SCALE = 0.75
COUPLING = 0.16
LR = 0.05          # NLMS step
BOOKS = [  # Project Gutenberg, public domain
    (1342, "Pride and Prejudice"), (84, "Frankenstein"),
    (11, "Alice's Adventures in Wonderland"), (1661, "Sherlock Holmes"),
    (1400, "Great Expectations"), (2701, "Moby Dick"),
    (2814, "Dubliners"), (219, "Heart of Darkness"),
]
REPO = "SimoesCTT/phase-forge"
STATE_PATH = "render/state.json"

def codebook_phase(sym, osc):
    h = ((sym * 0x9E3779B1) ^ (osc * 0x85EBCA6B) ^ 0x27D4EB2F) & 0xFFFFFFFF
    h ^= h >> 15; h = (h * 0x2C1B3C6D) & 0xFFFFFFFF
    h ^= h >> 12; h = (h * 0x297A2D39) & 0xFFFFFFFF
    h ^= h >> 15
    return h / 4294967296.0 * math.tau

CODE_R = [[math.cos(codebook_phase(s, i)) for i in range(N)] for s in range(NSYM)]
CODE_I = [[math.sin(codebook_phase(s, i)) for i in range(N)] for s in range(NSYM)]
_lo, _hi = math.log(0.02), math.log(1.2)
THETA = [math.exp(_lo + i / (N - 1) * (_hi - _lo)) for i in range(N)]
COS_T = [math.cos(t) for t in THETA]; SIN_T = [math.sin(t) for t in THETA]
DECAY = [min(0.995, max(0.5, 1.0 - DECAY_SCALE * t)) for t in THETA]
GC, GS = 0.73736887808, 0.67549029426  # golden angle

def sym_id(c):
    i = ALPHABET.find(c.lower())
    return i if i >= 0 else 0

class Brain:
    """128 phasors; context as phase/amplitude; readout learns online."""
    def __init__(self):
        self.zr = [0.0] * N; self.zi = [0.0] * N
        self.W = [[0.0] * (2 * N) for _ in range(NSYM)]  # readout
        self.steps = 0; self.correct = 0; self.book = ""; self.offset = 0
        self.lock = threading.Lock(); self.last_commit = 0; self.commits = 0
    def features(self):
        return self.zr + self.zi
    def step(self, sym):
        pr, pi = self.zr[:], self.zi[:]
        for i in range(N):
            prev = i - 1 if i else N - 1
            rr = DECAY[i] * (COS_T[i] * pr[i] - SIN_T[i] * pi[i])
            ri = DECAY[i] * (SIN_T[i] * pr[i] + COS_T[i] * pi[i])
            cr = COUPLING * (GC * pr[prev] - GS * pi[prev])
            ci = COUPLING * (GS * pr[prev] + GC * pi[prev])
            zr = rr + cr + ALPHA * CODE_R[sym][i]
            zi = ri + ci + ALPHA * CODE_I[sym][i]
            m = math.hypot(zr, zi)
            if m > 3.0: zr, zi = zr * 3.0 / m, zi * 3.0 / m
            self.zr[i], self.zi[i] = zr, zi
    def scores(self):
        f = self.features()
        return [sum(w * x for w, x in zip(row, f)) for row in self.W]
    def learn_char(self, sym, nxt):
        """Predict next symbol from current phase state, then NLMS update."""
        f = self.features(); sc = self.scores()
        pred = max(range(NSYM), key=lambda s: sc[s])
        if pred == nxt: self.correct += 1
        norm = sum(x * x for x in f) + 1.0
        for s in range(NSYM):
            target = 1.0 if s == nxt else 0.0
            err = target - sc[s]
            if abs(err) > 1e-9:
                g = LR * err / norm; row = self.W[s]
                for j in range(2 * N): row[j] += g * f[j]
        self.step(sym); self.steps += 1
        return pred
    def state(self):
        return {"steps": self.steps, "correct": self.correct,
                "accuracy": round(self.correct / self.steps, 4) if self.steps else 0,
                "book": self.book, "offset": self.offset, "commits": self.commits,
                "updated_unix": int(time.time()),
                "weights_sha256": hashlib.sha256(
                    json.dumps([[round(x, 5) for x in r] for r in self.W]).encode()
                ).hexdigest()[:16],
                "W": [[round(x, 5) for x in r] for r in self.W],
                "note": "Phase Forge Render learner: 128 phasors, NLMS readout, "
                        "public-domain literature. GitHub is its memory."}
    def load(self, st):
        if st.get("W") and len(st["W"]) == NSYM:
            self.W = [[float(x) for x in r] for r in st["W"]]
            self.steps = int(st.get("steps", 0)); self.correct = int(st.get("correct", 0))
            self.offset = int(st.get("offset", 0)); self.commits = int(st.get("commits", 0))

BRAIN = Brain()

def gh(method, path, payload=None):
    tok = os.environ.get("GITHUB_TOKEN", "")
    if not tok: return None
    req = urllib.request.Request(
        f"https://api.github.com{path}", method=method,
        data=json.dumps(payload).encode() if payload else None,
        headers={"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json",
                 "User-Agent": "phase-forge-render"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read() or b"{}")
    except Exception as e:
        print("github", method, path, "failed:", e, flush=True); return None

def load_state_from_github():
    # Public raw read needs no token.
    try:
        url = f"https://raw.githubusercontent.com/{REPO}/main/{STATE_PATH}"
        with urllib.request.urlopen(url, timeout=30) as r:
            BRAIN.load(json.loads(r.read()))
        print(f"resumed from GitHub state: steps={BRAIN.steps}", flush=True)
    except Exception as e:
        print("no prior GitHub state (fresh brain):", e, flush=True)

def commit_state():
    if not os.environ.get("GITHUB_TOKEN"):
        print("GITHUB_TOKEN unset: state kept in memory only this wake", flush=True)
        return False
    cur = gh("GET", f"/repos/{REPO}/contents/{STATE_PATH}")
    with BRAIN.lock: st = BRAIN.state()
    payload = {"message": "render: phase AI learned, state committed [skip ci]",
               "content": base64.b64encode(json.dumps(st).encode()).decode(),
               "branch": "main"}
    if cur and cur.get("sha"): payload["sha"] = cur["sha"]
    ok = gh("PUT", f"/repos/{REPO}/contents/{STATE_PATH}", payload)
    if ok:
        BRAIN.commits += 1; BRAIN.last_commit = time.time()
        print(f"state committed to GitHub (steps={st['steps']})", flush=True)
    return bool(ok)

def fetch_book(gid):
    url = f"https://www.gutenberg.org/files/{gid}/{gid}-0.txt"
    req = urllib.request.Request(url, headers={"User-Agent": "phase-forge-render"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", "ignore")

def learner():
    load_state_from_github()
    chunk = int(os.environ.get("LEARN_CHUNK", "20000"))
    commit_every = int(os.environ.get("COMMIT_EVERY_SEC", "900"))
    bi = 0
    while True:
        gid, title = BOOKS[bi % len(BOOKS)]; bi += 1
        try:
            text = fetch_book(gid)
        except Exception as e:
            print("fetch failed", title, e, flush=True); time.sleep(60); continue
        BRAIN.book = title
        ids = [sym_id(c) for c in text]
        pos = BRAIN.offset % max(1, len(ids) - chunk - 2) if BRAIN.offset else 0
        while pos + chunk < len(ids):
            with BRAIN.lock:
                for k in range(pos, pos + chunk):
                    BRAIN.learn_char(ids[k], ids[k + 1])
                BRAIN.offset = pos + chunk
            print(f"learned {title} @{pos} steps={BRAIN.steps} "
                  f"acc={BRAIN.correct/max(1,BRAIN.steps):.4f}", flush=True)
            if time.time() - BRAIN.last_commit >= commit_every:
                commit_state()
            pos += chunk
            time.sleep(1)  # yield CPU; free tier is 0.1 CPU
        BRAIN.offset = 0

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        from urllib.parse import urlparse, parse_qs
        u = urlparse(self.path); q = parse_qs(u.query)
        if u.path == "/health":
            self.send_json({"ok": True, "steps": BRAIN.steps, "book": BRAIN.book})
        elif u.path == "/state":
            with BRAIN.lock: st = BRAIN.state()
            st.pop("W", None); self.send_json(st)
        elif u.path in ("/predict", "/generate"):
            text = (q.get("text") or ["the quick brown fox"])[0][:500]
            with BRAIN.lock:
                zr, zi = BRAIN.zr[:], BRAIN.zi[:]
                for c in text: BRAIN.step(sym_id(c))
                sc = BRAIN.scores()
                top = sorted(range(NSYM), key=lambda s: -sc[s])[:5]
                gen = ""
                if u.path == "/generate":
                    for _ in range(160):
                        s = BRAIN.scores(); nxt = max(range(NSYM), key=lambda i: s[i])
                        gen += ALPHABET[nxt]; BRAIN.step(nxt)
                BRAIN.zr, BRAIN.zi = zr, zi  # asking must not disturb learning
            self.send_json({"text": text,
                            "next_top5": [{"char": ALPHABET[s], "score": round(sc[s], 4)} for s in top],
                            "generated": gen, "steps_learned": BRAIN.steps})
        elif u.path == "/":
            body = (f"<!doctype html><title>Phase Forge — alive on Render</title>"
                    f"<h1>Phase Forge</h1><p>Phase AI learning public-domain literature "
                    f"on free CPU. GitHub is its memory.</p>"
                    f"<p>Steps learned: {BRAIN.steps} · reading: {BRAIN.book or 'waking'} · "
                    f"<a href='/state'>state</a> · <a href='/predict?text=greetings%20my%20friend'>predict</a> · "
                    f"<a href='/generate?text=the%20quick%20brown%20fox'>generate</a> · "
                    f"<a href='https://simoesctt.github.io/phase-forge/'>webpage</a></p>").encode()
            self.send_response(200); self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body))); self.end_headers()
            self.wfile.write(body)
        else:
            self.send_json({"error": "not found"}, 404)

if __name__ == "__main__":
    threading.Thread(target=learner, daemon=True).start()
    port = int(os.environ.get("PORT", "10000"))
    print(f"phase-forge-render on :{port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()
