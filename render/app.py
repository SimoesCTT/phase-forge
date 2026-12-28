#!/usr/bin/env python3
"""Phase Forge on Render — the phase AI, awake on free compute.

Render (free web service) is the body: while awake it continuously
ingests licence-clean public-domain literature (Project Gutenberg),
learns online (symbol -> phases -> symbol, NLMS readout only, CPU,
AERA Quantum qpair+qborn features: tensor-product pair terms and
Born-rule |z|^2, the measured winner in the Rust bridge),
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
from operator import mul
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ALPHABET = " abcdefghijklmnopqrstuvwxyz0123456789.,;:!?'-()/\n\"_=#*+<>[]{}|&%$@\\`~^"
NSYM = len(ALPHABET)
N = 128            # oscillators per reservoir
K = int(os.environ.get("RESERVOIRS","4"))  # parallel reservoirs/books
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
DIM = 2 * N + 2 * N + N  # z (2N) + qpair (2N) + qborn (N) = 640

def sym_id(c):
    i = ALPHABET.find(c.lower())
    return i if i >= 0 else 0

class Brain:
    """128 phasors; context as phase/amplitude; readout learns online.
    Parallel brains differ by frequency shift + codebook phase offset,
    so each hears the same symbols in a different phase key."""
    def __init__(self, seed=0):
        self.seed=seed
        shift=seed*0.37
        self.cos_t=[math.cos(t+shift*0.01) for t in THETA]
        self.sin_t=[math.sin(t+shift*0.01) for t in THETA]
        self.code_r=[[math.cos(codebook_phase(s,i)+shift) for i in range(N)] for s in range(NSYM)] if seed else CODE_R
        self.code_i=[[math.sin(codebook_phase(s,i)+shift) for i in range(N)] for s in range(NSYM)] if seed else CODE_I
        self.zr = [0.0] * N; self.zi = [0.0] * N
        self.W = [[0.0] * DIM for _ in range(NSYM)]  # readout
        self.steps = 0; self.correct = 0; self.book = ""; self.offset = 0
        self.lock = threading.Lock(); self.last_commit = 0; self.commits = 0
    def features(self):
        # z, then AERA Quantum qpair (tensor-product pair terms for
        # paired oscillators i, i+N/2: z_i*z_j and z_i*conj(z_j),
        # phase sum/difference) and qborn (Born probabilities |z|^2).
        # Same order as the Rust symbol bridge. Classical simulation
        # of Americo's CTT Quantum Engine primitives; no quantum claim.
        zr, zi, half = self.zr, self.zi, N // 2
        f = zr + zi
        f += [zr[i]*zr[i+half] - zi[i]*zi[i+half] for i in range(half)]
        f += [zr[i]*zi[i+half] + zi[i]*zr[i+half] for i in range(half)]
        f += [zr[i]*zr[i+half] + zi[i]*zi[i+half] for i in range(half)]
        f += [zi[i]*zr[i+half] - zr[i]*zi[i+half] for i in range(half)]
        f += [zr[i]*zr[i] + zi[i]*zi[i] for i in range(N)]
        return f
    def step(self, sym):
        pr, pi = self.zr[:], self.zi[:]
        for i in range(N):
            prev = i - 1 if i else N - 1
            rr = DECAY[i] * (self.cos_t[i] * pr[i] - self.sin_t[i] * pi[i])
            ri = DECAY[i] * (self.sin_t[i] * pr[i] + self.cos_t[i] * pi[i])
            cr = COUPLING * (GC * pr[prev] - GS * pi[prev])
            ci = COUPLING * (GS * pr[prev] + GC * pi[prev])
            zr = rr + cr + ALPHA * self.code_r[sym][i]
            zi = ri + ci + ALPHA * self.code_i[sym][i]
            m = math.hypot(zr, zi)
            if m > 3.0: zr, zi = zr * 3.0 / m, zi * 3.0 / m
            self.zr[i], self.zi[i] = zr, zi
    def scores(self):
        f = self.features()
        return [sum(map(mul, row, f)) for row in self.W]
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
                for j in range(DIM): row[j] += g * f[j]
        self.step(sym); self.steps += 1
        return pred
    def state(self):
        return {"steps": self.steps, "correct": self.correct,
                "accuracy": round(self.correct / self.steps, 4) if self.steps else 0,
                "book": self.book, "offset": self.offset, "commits": self.commits, "seed": self.seed,
                "updated_unix": int(time.time()),
                "weights_sha256": hashlib.sha256(
                    json.dumps([[round(x, 5) for x in r] for r in self.W]).encode()
                ).hexdigest()[:16],
                "W": [[round(x, 4) for x in r] for r in self.W],
                "quantum": "qpair+qborn", "dim": DIM,
                "note": "Phase Forge Render learner: 128 phasors, AERA Quantum "
                        "qpair+qborn features, NLMS readout, public-domain "
                        "literature. GitHub is its memory."}
    def load(self, st):
        if st.get("W") and len(st["W"]) == NSYM:
            # Migrate old readout widths (pre-quantum 2N) by zero-padding:
            # prior learning preserved, new quantum features start at 0.
            self.W = [[float(x) for x in (list(r) + [0.0] * DIM)[:DIM]] for r in st["W"]]
            self.steps = int(st.get("steps", 0)); self.correct = int(st.get("correct", 0))
            self.offset = int(st.get("offset", 0)); self.commits = int(st.get("commits", 0))

BRAINS=[Brain(seed=k) for k in range(K)]
BRAIN=BRAINS[0]  # back-compat: old state loads into brain 0
def ensemble_scores():
    tot=[0.0]*NSYM
    for b in BRAINS:
        for i,v in enumerate(b.scores()): tot[i]+=v/len(BRAINS)
    return tot
def total_steps(): return sum(b.steps for b in BRAINS)

def gh(method, path, payload=None):
    tok = os.environ.get("GITHUB_TOKEN", "")
    if not tok: return None
    req = urllib.request.Request(
        f"https://api.github.com{path}", method=method,
        data=json.dumps(payload).encode() if payload else None,
        headers={"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json",
                 "User-Agent": "phase-forge-render"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read() or b"{}")
    except Exception as e:
        print("github", method, path, "failed:", e, flush=True); return None

def load_state_from_github():
    # Public raw read needs no token.
    try:
        url = f"https://raw.githubusercontent.com/{REPO}/main/{STATE_PATH}"
        with urllib.request.urlopen(url, timeout=30) as r:
            st=json.loads(r.read())
            if st.get("brains"):
                for b,bs in zip(BRAINS,st["brains"]): b.load(bs)
            else: BRAIN.load(st)
        print(f"resumed from GitHub state: steps={total_steps()}", flush=True)
    except Exception as e:
        print("no prior GitHub state (fresh brain):", e, flush=True)

def commit_state():
    if not os.environ.get("GITHUB_TOKEN"):
        print("GITHUB_TOKEN unset: state kept in memory only this wake", flush=True)
        return False
    cur = gh("GET", f"/repos/{REPO}/contents/{STATE_PATH}")
    st={"reservoirs":len(BRAINS),"steps":total_steps(),"brains":[b.state() for b in BRAINS]}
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

def learner_one(brain, start_book):
    chunk = int(os.environ.get("LEARN_CHUNK", "5000"))
    bi = start_book
    while True:
        gid, title = BOOKS[bi % len(BOOKS)]; bi += len(BRAINS)
        try: text = fetch_book(gid)
        except Exception as e:
            print("fetch failed", title, e, flush=True); time.sleep(60); continue
        brain.book = title
        ids = [sym_id(c) for c in text]
        pos = brain.offset % max(1, len(ids) - chunk - 2) if brain.offset else 0
        while pos + chunk < len(ids):
            with brain.lock:
                for k in range(pos, pos + chunk):
                    brain.learn_char(ids[k], ids[k + 1])
                brain.offset = pos + chunk
            print(f"[brain{brain.seed}] {title} @{pos} steps={brain.steps} total={total_steps()} acc={brain.correct/max(1,brain.steps):.4f}", flush=True)
            pos += chunk; time.sleep(0.2)
        brain.offset = 0

def committer():
    commit_every = int(os.environ.get("COMMIT_EVERY_SEC", "900"))
    time.sleep(30)  # commit soon after wake: pushes/restarts must not lose learning
    while True:
        if time.time() - BRAIN.last_commit >= commit_every: commit_state()
        time.sleep(60)

PEERS = ["https://phase-forge.onrender.com/health",
         "https://phase-forge-v4h3.onrender.com/health"]

def peer_pinger():
    # Both Render learners ping each other every 10 minutes so neither
    # sleeps (free tier sleeps after ~15 idle minutes). The GitHub
    # keepalive workflow wakes Render 1; Render 1 then wakes Render 2.
    while True:
        for url in PEERS:
            try:
                with urllib.request.urlopen(url, timeout=120) as r: r.read()
            except Exception as e:
                print(f"[peer] ping {url} failed: {e}", flush=True)
        time.sleep(600)

def learner():
    load_state_from_github()
    for k,b in enumerate(BRAINS):
        threading.Thread(target=learner_one,args=(b,k),daemon=True).start()
    threading.Thread(target=peer_pinger, daemon=True).start()
    committer()

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        from urllib.parse import urlparse, parse_qs
        u = urlparse(self.path); q = parse_qs(u.query)
        if u.path == "/health":
            self.send_json({"ok": True, "steps": total_steps(), "reservoirs": len(BRAINS), "quantum": "qpair+qborn", "dim": DIM, "books": [b.book for b in BRAINS]})
        elif u.path == "/state":
            st={"reservoirs":len(BRAINS),"steps":total_steps(),
            "brains":[{k:v for k,v in b.state().items() if k!="W"} for b in BRAINS]}
            self.send_json(st)
        elif u.path in ("/predict", "/generate"):
            text = (q.get("text") or ["the quick brown fox"])[0][:500]
            saved=[(b.zr[:],b.zi[:]) for b in BRAINS]
            for b in BRAINS:
                for c in text: b.step(sym_id(c))
            sc = ensemble_scores()
            top = sorted(range(NSYM), key=lambda s: -sc[s])[:5]
            gen = ""
            if u.path == "/generate":
                for _ in range(160):
                    s = ensemble_scores(); nxt = max(range(NSYM), key=lambda i: s[i])
                    gen += ALPHABET[nxt]
                    for b in BRAINS: b.step(nxt)
            for b,(zr,zi) in zip(BRAINS,saved): b.zr,b.zi=zr,zi
            self.send_json({"text": text,
                            "next_top5": [{"char": ALPHABET[s], "score": round(sc[s], 4)} for s in top],
                            "generated": gen, "steps_learned": total_steps(), "reservoirs": len(BRAINS)})
        elif u.path == "/":
            body = (f"<!doctype html><title>Phase Forge — alive on Render</title>"
                    f"<h1>Phase Forge</h1><p>Phase AI learning public-domain literature "
                    f"on free CPU. GitHub is its memory.</p>"
                    f"<p>{len(BRAINS)} parallel reservoirs · steps learned: {total_steps()} · reading: {', '.join(b.book or 'waking' for b in BRAINS)} · "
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
