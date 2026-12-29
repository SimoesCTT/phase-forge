#!/usr/bin/env python3
# Copyright © 2026 Americo Simoes (OLYSSIPO / SimoesCTT). All rights reserved.
# Phase Forge Source-Available Licence 1.0 — see LICENSE / COPYRIGHT.md. Not open source.
"""Launcher: exec the Rust learner core if present (2026-12-29).
Python below remains the fallback (PF_PYTHON=1 forces it)."""
import os, sys
_here = os.path.dirname(os.path.abspath(__file__))
_bin = os.path.join(_here, "phase-forge-learner")
if __name__ == "__main__" and os.environ.get("PF_PYTHON") != "1" and os.path.isfile(_bin):
    try:
        os.chmod(_bin, 0o755)
        os.execv(_bin, [_bin])
    except Exception as e:
        print(f"rust learner exec failed, python fallback: {e}", flush=True)
"""Phase Forge on Render — the phase AI, awake on free compute.

Render (free web service) is the body: while awake it continuously
ingests licence-clean text only — public-domain literature and
dialogue plays (Project Gutenberg), RSS/Atom tech+science feeds
(NASA/NIST US-government public domain, PLOS/eLife CC BY, Rust blog
MIT/Apache, Stack Overflow CC BY-SA), and Americo's own repo docs —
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

Distillation teacher (2026-12-29): a teacher feeds dialogue all day.
No-key default: licence-clean dialogue corpora streamed from the
Hugging Face datasets-server (Dolly-15k CC BY-SA-3.0, OpenAssistant
oasst1 Apache-2.0) — conversation shape, user:/assistant: turns.
Optional live teacher: OPENROUTER_API_KEY (free account, no card)
calls ONLY a `:free` model / the openrouter/free router, hourly per
instance (<=48/day across both Renders, under the 50/day free cap);
paid model ids are refused in code, 402/429 just backs off.
Hugging Face hosted inference is deliberately NOT used: free
accounts no longer get inference credits there, so it would bill.
Honest scope: text-level distillation (teacher words), not logits
or weights; the student still learns by phase prediction.
"""
import base64, hashlib, html, json, math, os, re, threading, time, urllib.request
import xml.etree.ElementTree as ET
from urllib.parse import urlparse as _urlparse
from urllib.robotparser import RobotFileParser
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
BOOKS = [  # Project Gutenberg, public domain; dialogue-heavy plays
    # and novels included on purpose: conversation shape, not just prose.
    (1342, "Pride and Prejudice"), (84, "Frankenstein"),
    (11, "Alice's Adventures in Wonderland"), (1661, "Sherlock Holmes"),
    (1400, "Great Expectations"), (2701, "Moby Dick"),
    (2814, "Dubliners"), (219, "Heart of Darkness"),
    (158, "Emma"), (161, "Sense and Sensibility"),
    (105, "Persuasion"), (1260, "Jane Eyre"),
    (768, "Wuthering Heights"), (345, "Dracula"),
    (174, "The Picture of Dorian Gray"), (35, "The Time Machine"),
    (36, "The War of the Worlds"), (74, "Tom Sawyer"),
    (514, "Little Women"), (120, "Treasure Island"),
    (12, "Through the Looking-Glass"),
    (844, "The Importance of Being Earnest (play)"),
    (3825, "Pygmalion (play)"), (1513, "Romeo and Juliet (play)"),
]
# Licence-clean continuous feeds only. Excluded on purpose: arXiv
# (per-paper licences vary), Hacker News / commercial news (copyrighted),
# CC-NC dialogue datasets. Attribution for CC sources is in render/README.
FEEDS = [  # (name, url, licence)
    ("NASA Science", "https://science.nasa.gov/feed/", "US gov public domain"),
    ("NASA Technology", "https://www.nasa.gov/technology/feed/", "US gov public domain"),
    ("NIST News", "https://www.nist.gov/news-events/news/rss.xml", "US gov public domain"),
    ("NIST Information Technology", "https://www.nist.gov/news-events/information%20technology/rss.xml", "US gov public domain"),
    ("PLOS ONE", "https://journals.plos.org/plosone/feed/atom", "CC BY"),
    ("PLOS Computational Biology", "https://journals.plos.org/ploscompbiol/feed/atom", "CC BY"),
    ("eLife", "https://elifesciences.org/rss/recent.xml", "CC BY"),
    ("Rust Blog", "https://blog.rust-lang.org/feed.xml", "MIT/Apache-2.0"),
    ("Stack Overflow rust", "https://stackoverflow.com/feeds/tag?tagnames=rust&sort=newest", "CC BY-SA"),
    ("Stack Overflow python", "https://stackoverflow.com/feeds/tag?tagnames=python&sort=newest", "CC BY-SA"),
    ("Stack Overflow machine-learning", "https://stackoverflow.com/feeds/tag?tagnames=machine-learning&sort=newest", "CC BY-SA"),
]
EXTRA_SOURCES = [  # JSON APIs, licence-clean equivalents of what the
    # big AI diets use: Wikipedia (CC BY-SA) and CC-BY AI papers via
    # OpenAlex (CC0 metadata). arXiv itself is excluded: its export API
    # is robots-disallowed for us and per-paper licences vary; the
    # OpenAlex primary_location.license:cc-by filter is the clean cut.
    # Wikipedia's own /w/api.php + REST featured feed are also
    # robots-disallowed; api.wikimedia.org featured feed is allowed.
    ("Wikipedia featured", "CC BY-SA"),
    ("OpenAlex AI papers (CC-BY)", "CC BY"),
    ("Europe PMC AI papers (CC-BY)", "CC BY"),
]
CODE_TEXTS = [  # Americo's own repos: code + docs, his licence, his call
    ("Aegis README (code/docs)", "https://raw.githubusercontent.com/SimoesCTT/aegis-ai-blocker/main/README.md"),
    ("Phase Forge README (code/docs)", "https://raw.githubusercontent.com/SimoesCTT/phase-forge/main/README.md"),
    ("UniC README (code/docs)", "https://raw.githubusercontent.com/SimoesCTT/UniC/main/README.md"),
]
# The two Render instances run identical code; shard their starting
# points by hostname so they read different books first instead of
# duplicating each other step for step.
INSTANCE_SHIFT = int(hashlib.sha256(
    os.environ.get("RENDER_EXTERNAL_HOSTNAME", "local").encode()).hexdigest()[:4], 16)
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
        self.source = ""  # current diet label: book / feed / code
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
        """Step the current symbol in, predict the next, NLMS update.
        Alignment fixed 2026-12-29: this used to score/update BEFORE
        stepping `sym`, so it learned to predict `nxt` without seeing
        the current character, while /generate steps first — measured
        on held-out books: 22.6% top-1 scored pre-step vs 13.5% as
        served. Training and generation now use the same alignment;
        existing weights adapt online. Same maths, list-comprehension
        inner loops: on Render's 0.1 CPU the readout update is the
        whole budget, so it must be fast."""
        self.step(sym)
        f = self.features()
        sc = [sum(map(mul, row, f)) for row in self.W]
        pred = max(range(NSYM), key=lambda s: sc[s])
        if pred == nxt: self.correct += 1
        norm = sum(map(mul, f, f)) + 1.0
        for s, row in enumerate(self.W):
            err = (1.0 if s == nxt else 0.0) - sc[s]
            if abs(err) > 1e-9:
                g = LR * err / norm
                self.W[s] = [w + g * x for w, x in zip(row, f)]
        self.steps += 1
        return pred
    def state(self):
        return {"steps": self.steps, "correct": self.correct,
                "accuracy": round(self.correct / self.steps, 4) if self.steps else 0,
                "book": self.book, "source": self.source, "offset": self.offset, "commits": self.commits, "seed": self.seed,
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

# Continuous-feed bookkeeping. Seen item hashes persist in the GitHub
# state commit (capped), so a wake does not relearn yesterday's items.
FEED = {"seen": set(), "items_learned": 0, "chars_learned": 0,
        "last_poll_unix": 0, "polls": 0, "errors": {}, "active": 0, "lock": threading.Lock()}
def feed_summary():
    with FEED["lock"]:
        return {"feeds": [f[0] for f in FEEDS] + [e[0] for e in EXTRA_SOURCES], "items_learned": FEED["items_learned"],
                "chars_learned": FEED["chars_learned"], "polls": FEED["polls"],
                "last_poll_unix": FEED["last_poll_unix"], "errors": dict(FEED["errors"])}

# Distillation teacher bookkeeping. Offsets/items persist in the GitHub
# state commit; hostname sharding starts the two Renders at different
# rows so they do not learn identical dialogue in lockstep.
TEACHER = {"dolly_offset": INSTANCE_SHIFT % 15011,
           "oasst_offset": INSTANCE_SHIFT % 84437,
           "items_learned": 0, "chars_learned": 0, "cycles": 0,
           "live_calls": 0, "live_items": 0, "last_unix": 0,
           "errors": {}, "lock": threading.Lock()}
def teacher_summary():
    with TEACHER["lock"]:
        return {"sources": ["Dolly-15k dialogue (CC BY-SA-3.0, Hugging Face)",
                            "OpenAssistant oasst1 dialogue (Apache-2.0, Hugging Face)",
                            "OpenRouter :free live teacher (only if OPENROUTER_API_KEY set)"],
                "items_learned": TEACHER["items_learned"],
                "chars_learned": TEACHER["chars_learned"],
                "cycles": TEACHER["cycles"], "live_calls": TEACHER["live_calls"],
                "live_items": TEACHER["live_items"],
                "live_configured": bool(os.environ.get("OPENROUTER_API_KEY")),
                "dolly_offset": TEACHER["dolly_offset"],
                "oasst_offset": TEACHER["oasst_offset"],
                "last_unix": TEACHER["last_unix"], "errors": dict(TEACHER["errors"])}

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
            with FEED["lock"]:
                FEED["seen"] = set(st.get("feed_seen", [])[-4000:])
                FEED["items_learned"] = int(st.get("feed_items_learned", 0))
            t = st.get("teacher") or {}
            with TEACHER["lock"]:
                # Keep this instance's shard if no saved offset yet.
                if t.get("dolly_offset") is not None:
                    TEACHER["dolly_offset"] = int(t["dolly_offset"]) % 15011
                if t.get("oasst_offset") is not None:
                    TEACHER["oasst_offset"] = int(t["oasst_offset"]) % 84437
                TEACHER["items_learned"] = int(t.get("items_learned", 0))
                TEACHER["chars_learned"] = int(t.get("chars_learned", 0))
        print(f"resumed from GitHub state: steps={total_steps()}", flush=True)
    except Exception as e:
        print("no prior GitHub state (fresh brain):", e, flush=True)

def commit_state():
    if not os.environ.get("GITHUB_TOKEN"):
        print("GITHUB_TOKEN unset: state kept in memory only this wake", flush=True)
        return False
    cur = gh("GET", f"/repos/{REPO}/contents/{STATE_PATH}")
    with FEED["lock"]:
        seen = sorted(FEED["seen"])[-4000:]; items = FEED["items_learned"]
    with TEACHER["lock"]:
        teacher = {k: TEACHER[k] for k in
                   ("dolly_offset", "oasst_offset", "items_learned", "chars_learned")}
    st={"reservoirs":len(BRAINS),"steps":total_steps(),"brains":[b.state() for b in BRAINS],
        "feed_seen":seen,"feed_items_learned":items,"teacher":teacher}
    payload = {"message": "render: phase AI learned, state committed [skip ci]",
               "content": base64.b64encode(json.dumps(st).encode()).decode(),
               "branch": "main"}
    if cur and cur.get("sha"): payload["sha"] = cur["sha"]
    ok = gh("PUT", f"/repos/{REPO}/contents/{STATE_PATH}", payload)
    if ok:
        BRAIN.commits += 1; BRAIN.last_commit = time.time()
        print(f"state committed to GitHub (steps={st['steps']})", flush=True)
    return bool(ok)

_ROBOTS = {}
def robots_allow(url):
    """Respect robots.txt (cached per host). If robots cannot be read,
    allow: feeds/books here are published for syndication/reading, and
    a missing robots file is not a prohibition. Explicit Disallow wins."""
    host = _urlparse(url).netloc
    if host not in _ROBOTS:
        rp = RobotFileParser()
        try:
            req = urllib.request.Request(f"https://{host}/robots.txt", headers={
                "User-Agent": "phase-forge-render (licence-clean learner)"})
            with urllib.request.urlopen(req, timeout=20) as r:
                rp.parse(r.read().decode("utf-8", "ignore").splitlines())
        except Exception:
            rp = None  # unreadable robots is not a prohibition
        _ROBOTS[host] = rp
    rp = _ROBOTS[host]
    return True if rp is None else rp.can_fetch("phase-forge-render", url)

def fetch_text(url, timeout=60):
    if not robots_allow(url):
        raise PermissionError(f"robots.txt disallows {url}")
    req = urllib.request.Request(url, headers={
        "User-Agent": "phase-forge-render (licence-clean learner; +https://simoesctt.github.io/phase-forge/)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "ignore")

def fetch_book(gid):
    text = fetch_text(f"https://www.gutenberg.org/files/{gid}/{gid}-0.txt")
    # Strip the Gutenberg header/footer: licence boilerplate is not diet.
    m = re.search(r"\*\*\* START OF.*?\*\*\*", text, re.S)
    if m: text = text[m.end():]
    m = re.search(r"\*\*\* END OF", text)
    if m: text = text[:m.start()]
    return text

def learn_text(brain, text, label, chunk=250, pause=0.02, priority=False):
    """Learn a bounded text in small chunks, yielding the CPU between
    chunks so HTTP and the book threads are not starved on 0.1 CPU."""
    ids = [sym_id(c) for c in text]
    brain.source = label
    if priority:
        with FEED["lock"]: FEED["active"] += 1
    try:
        return _learn_ids(brain, ids, chunk, pause)
    finally:
        if priority:
            with FEED["lock"]: FEED["active"] -= 1

def _learn_ids(brain, ids, chunk, pause):
    for pos in range(0, max(0, len(ids) - 1), chunk):
        seg = ids[pos:pos + chunk + 1]
        with brain.lock:
            for k in range(len(seg) - 1):
                brain.learn_char(seg[k], seg[k + 1])
        if pause: time.sleep(pause)
    return max(0, len(ids) - 1)

_TAG = re.compile(r"<[^>]+>")
def clean_html(s):
    return re.sub(r"\s+", " ", html.unescape(_TAG.sub(" ", s or ""))).strip()

def parse_feed(xml_text):
    """RSS 2.0 + Atom, stdlib only. Returns [(guid, title, summary)]."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        # Some publishers emit bare & / control chars (NASA Science did):
        # sanitize and retry once rather than dropping the feed.
        fixed = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", xml_text)
        fixed = re.sub(r'"(?=[a-zA-Z_][\w.:-]*=)', '" ', fixed)  # glued attrs
        fixed = re.sub(r"&(?!(#\d+|#x[0-9a-fA-F]+|[a-zA-Z]+);)", "&amp;", fixed)
        # HTML entities (&nbsp; etc.) are undefined in XML: expand them.
        fixed = re.sub(r"&([a-zA-Z]+);",
                       lambda mm: mm.group(0) if mm.group(1) in
                       ("amp", "lt", "gt", "quot", "apos")
                       else html.unescape(mm.group(0)), fixed)
        root = ET.fromstring(fixed)
    items = []
    for el in root.iter():
        if el.tag.rsplit("}", 1)[-1] not in ("item", "entry"):
            continue
        fields = {}
        for child in el:
            name = child.tag.rsplit("}", 1)[-1]
            if name == "link" and not (child.text or "").strip():
                fields[name] = child.get("href", "")
            elif name in ("title", "description", "summary", "guid", "id", "link"):
                fields.setdefault(name, "".join(child.itertext()).strip())
        title = clean_html(fields.get("title", ""))
        summary = clean_html(fields.get("description") or fields.get("summary", ""))
        guid = fields.get("guid") or fields.get("id") or fields.get("link") or title
        if title or summary:
            items.append((guid, title, summary))
    return items

def extra_items():
    """Wikipedia featured + OpenAlex CC-BY AI papers. [(source,guid,title,text)]"""
    import datetime
    out = []
    d = datetime.datetime.now(datetime.timezone.utc).date() - datetime.timedelta(days=1)
    try:
        j = json.loads(fetch_text(
            f"https://api.wikimedia.org/feed/v1/wikipedia/en/featured/{d:%Y/%m/%d}", timeout=45))
        tfa = j.get("tfa") or {}
        if tfa.get("extract"):
            out.append(("Wikipedia featured", f"tfa-{d}-{tfa.get('title')}",
                        tfa.get("title", ""), tfa["extract"]))
        for a in ((j.get("mostread") or {}).get("articles") or [])[:5]:
            if a.get("extract"):
                out.append(("Wikipedia featured", f"mr-{d}-{a.get('title')}",
                            a.get("title", ""), a["extract"]))
        for o in (j.get("onthisday") or [])[:5]:
            if o.get("text"):
                out.append(("Wikipedia featured", f"otd-{d}-{o['text'][:60]}",
                            "On this day", o["text"]))
    except Exception as e:
        print(f"[feed] Wikipedia featured failed: {e}", flush=True)
        with FEED["lock"]: FEED["errors"]["Wikipedia featured"] = str(e)[:120]
    try:
        url = ("https://api.openalex.org/works?filter=primary_location.license:cc-by,"
               "concepts.id:C154945302&sort=publication_date:desc&per-page=10"
               "&select=id,title,abstract_inverted_index,publication_date"
               "&mailto=amexsimoes@gmail.com")
        j = json.loads(fetch_text(url, timeout=45))
        for w in j.get("results", []):
            inv = w.get("abstract_inverted_index") or {}
            words = sorted(((pos, word) for word, poss in inv.items() for pos in poss))
            abstract = " ".join(word for _, word in words)
            if w.get("title"):
                out.append(("OpenAlex AI papers (CC-BY)", w.get("id", w["title"]),
                            w["title"], abstract))
    except Exception as e:
        print(f"[feed] OpenAlex failed: {e}", flush=True)
        with FEED["lock"]: FEED["errors"]["OpenAlex AI papers (CC-BY)"] = str(e)[:120]
    try:
        from urllib.parse import quote as _q
        q = _q('("machine learning" OR "artificial intelligence") '
               'AND OPEN_ACCESS:Y AND LICENSE:"cc by"')
        url = (f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={q}"
               "&format=json&pageSize=10&sort_date:y&resultType=core")
        j = json.loads(fetch_text(url, timeout=45))
        for r in (j.get("resultList") or {}).get("result", []):
            if r.get("license") == "cc by" and r.get("title"):
                out.append(("Europe PMC AI papers (CC-BY)",
                            r.get("id") or r["title"], r["title"],
                            clean_html(r.get("abstractText") or "")))
    except Exception as e:
        print(f"[feed] Europe PMC failed: {e}", flush=True)
        with FEED["lock"]: FEED["errors"]["Europe PMC AI papers (CC-BY)"] = str(e)[:120]
    return out

def feed_learner():
    """Poll licence-clean feeds; learn only new items, round-robin
    across brains, capped per poll so a backlog cannot monopolise
    the free CPU. Poll interval default 30 min: polite, continuous."""
    poll = int(os.environ.get("FEED_POLL_SEC", "1800"))
    max_items = int(os.environ.get("FEED_MAX_ITEMS", "5"))
    char_budget = int(os.environ.get("FEED_CHAR_BUDGET", "6000"))
    time.sleep(20)  # let books/state load first
    turn = INSTANCE_SHIFT
    while True:
        budget = char_budget
        for name, url, licence in FEEDS:
            try:
                items = parse_feed(fetch_text(url, timeout=45))[:max_items]
            except Exception as e:
                with FEED["lock"]: FEED["errors"][name] = str(e)[:120]
                print(f"[feed] {name} failed: {e}", flush=True); continue
            with FEED["lock"]: FEED["errors"].pop(name, None)
            for guid, title, summary in items:
                if budget <= 0: break  # unseen items wait for next poll
                h = hashlib.sha256(f"{name}|{guid}".encode()).hexdigest()[:16]
                with FEED["lock"]:
                    if h in FEED["seen"]: continue
                    FEED["seen"].add(h)
                text = f"\n{name}: {title}. {summary}\n"[:1500]
                budget -= len(text)
                brain = BRAINS[turn % len(BRAINS)]; turn += 1
                n = learn_text(brain, text, f"feed:{name}", priority=True)
                with FEED["lock"]:
                    FEED["items_learned"] += 1; FEED["chars_learned"] += n
                print(f"[feed] {name} -> brain{brain.seed} '{title[:60]}' "
                      f"items={FEED['items_learned']} total={total_steps()}", flush=True)
            time.sleep(2)  # polite spacing between publishers
        for name, guid, title, summary in extra_items():
            if budget <= 0: break
            h = hashlib.sha256(f"{name}|{guid}".encode()).hexdigest()[:16]
            with FEED["lock"]:
                if h in FEED["seen"]: continue
                FEED["seen"].add(h)
            text = f"\n{name}: {title}. {summary}\n"[:1500]
            budget -= len(text)
            brain = BRAINS[turn % len(BRAINS)]; turn += 1
            n = learn_text(brain, text, f"feed:{name}", priority=True)
            with FEED["lock"]:
                FEED["items_learned"] += 1; FEED["chars_learned"] += n
            print(f"[feed] {name} -> brain{brain.seed} '{title[:60]}' "
                  f"items={FEED['items_learned']} total={total_steps()}", flush=True)
        # Code diet: own-repo docs, refreshed each poll cycle, small.
        for label, url in CODE_TEXTS:
            try: text = fetch_text(url, timeout=45)
            except Exception as e:
                print(f"[code] {label} failed: {e}", flush=True); continue
            h = hashlib.sha256(text.encode()).hexdigest()[:16]
            with FEED["lock"]:
                if h in FEED["seen"]: continue
                FEED["seen"].add(h)
            brain = BRAINS[turn % len(BRAINS)]; turn += 1
            learn_text(brain, text[:20000], f"code:{label}", priority=True)
            print(f"[code] {label} -> brain{brain.seed} total={total_steps()}", flush=True)
        with FEED["lock"]:
            FEED["polls"] += 1; FEED["last_poll_unix"] = int(time.time())
            if len(FEED["seen"]) > 8000:  # bound memory
                FEED["seen"] = set(sorted(FEED["seen"])[-4000:])
        time.sleep(poll)

def hf_rows(dataset, offset, length):
    """Hugging Face datasets-server rows API: free, no key, no payment.
    Only licence-clean dialogue corpora are ever requested here."""
    from urllib.parse import quote as _q
    url = (f"https://datasets-server.huggingface.co/rows?dataset={_q(dataset, safe='')}"
           f"&config=default&split=train&offset={offset}&length={length}")
    j = json.loads(fetch_text(url, timeout=45))
    return [r["row"] for r in j.get("rows", [])], int(j.get("num_rows_total") or 0)

TEACHER_TOPICS = [
    "greeting a friend and asking how their day is going",
    "explaining how rain forms, simply",
    "helping someone fix a bicycle tyre",
    "asking for directions in a new city",
    "explaining what a computer program is",
    "talking about cooking rice well",
    "helping a student understand fractions",
    "discussing the weather in Singapore",
    "explaining why the moon changes shape",
    "helping someone write a polite email",
    "talking about football and cricket",
    "explaining how to plant tomatoes",
    "helping someone learn to code in Rust",
    "discussing a good book and why it matters",
    "explaining electricity to a child",
    "planning a trip to the beach",
    "helping someone fix a leaking tap",
    "talking about music and learning an instrument",
    "explaining what gravity does",
    "helping someone save money each week",
    "discussing history: how ships crossed oceans",
    "explaining how vaccines train the body",
    "helping someone choose a phone",
    "talking about the stars and planets",
]

def openrouter_teacher():
    """Optional live teacher. FREE ONLY, enforced here: the model id
    must be openrouter/free or end in :free, anything else is refused
    before any request, so this can never bill. No key -> no calls.
    Returns dialogue text or None; 402/429/errors just back off."""
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        return None
    model = os.environ.get("TEACHER_MODEL", "openrouter/free")
    if model != "openrouter/free" and not model.endswith(":free"):
        with TEACHER["lock"]:
            TEACHER["errors"]["openrouter"] = f"refused non-free model {model}"
        print(f"[teacher] refused non-free model {model}", flush=True)
        return None
    topic = TEACHER_TOPICS[(int(time.time()) // 3600 + INSTANCE_SHIFT)
                          % len(TEACHER_TOPICS)]
    payload = {"model": model, "max_tokens": 400, "temperature": 0.8,
               "messages": [
                   {"role": "system", "content":
                    "Write a short, natural teaching dialogue. Plain English, "
                    "short sentences. Format exactly as alternating lines "
                    "starting 'user:' and 'assistant:'. No preamble."},
                   {"role": "user", "content":
                    f"A dialogue about {topic}. Six to ten exchanges."}]}
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions", method="POST",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}",
                 "Content-Type": "application/json",
                 "User-Agent": "phase-forge-render (free teacher)"})
    with TEACHER["lock"]:
        TEACHER["live_calls"] += 1
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            j = json.loads(r.read())
        text = j["choices"][0]["message"]["content"].strip()
        with TEACHER["lock"]:
            TEACHER["errors"].pop("openrouter", None)
        return text[:3000] if text else None
    except Exception as e:  # 402 no credits / 429 free cap: stop, never pay
        with TEACHER["lock"]:
            TEACHER["errors"]["openrouter"] = str(e)[:120]
        print(f"[teacher] openrouter free call failed, backing off: {e}", flush=True)
        return None

def teacher_learner():
    """Distillation diet, all day while awake: every cycle pull a small
    batch of licence-clean dialogue (Dolly + OpenAssistant) from the
    Hugging Face datasets-server, format as user:/assistant: turns,
    learn round-robin across brains with feed priority. Hourly, if a
    free OpenRouter key is configured, one live-teacher dialogue joins
    (2 instances x 24 = 48/day, under the 50/day :free cap)."""
    every = int(os.environ.get("TEACHER_EVERY_SEC", "600"))
    rows = int(os.environ.get("TEACHER_ROWS", "6"))
    budget_max = int(os.environ.get("TEACHER_CHAR_BUDGET", "4500"))
    time.sleep(45)  # let state/books/feeds settle first
    turn = INSTANCE_SHIFT
    last_live = 0.0
    while True:
        budget = budget_max
        texts = []  # (label, text)
        # Dolly-15k: human instruction/response, CC BY-SA-3.0.
        try:
            with TEACHER["lock"]:
                off = TEACHER["dolly_offset"]
            batch, total = hf_rows("databricks/databricks-dolly-15k", off, rows)
            with TEACHER["lock"]:
                TEACHER["dolly_offset"] = (off + max(1, len(batch))) % (total or 15011)
                TEACHER["errors"].pop("dolly", None)
            for r in batch:
                q, a = (r.get("instruction") or "").strip(), (r.get("response") or "").strip()
                if q and a:
                    texts.append(("teacher:dolly",
                                  f"\nuser: {q}\nassistant: {a}\n"[:1100]))
        except Exception as e:
            with TEACHER["lock"]:
                TEACHER["errors"]["dolly"] = str(e)[:120]
            print(f"[teacher] dolly failed: {e}", flush=True)
        # OpenAssistant oasst1: human dialogue, Apache-2.0. English,
        # not deleted, not synthetic; role becomes the turn label.
        try:
            with TEACHER["lock"]:
                off = TEACHER["oasst_offset"]
            # English rows cluster by conversation tree, so scan a
            # wider window and keep the first `rows` English turns.
            batch, total = hf_rows("OpenAssistant/oasst1", off, rows * 8)
            with TEACHER["lock"]:
                TEACHER["oasst_offset"] = (off + max(1, len(batch))) % (total or 84437)
                TEACHER["errors"].pop("oasst", None)
            kept = 0
            for r in batch:
                if kept >= rows:
                    break
                if (r.get("lang") != "en" or r.get("deleted")
                        or r.get("synthetic") or r.get("review_result") is False):
                    continue
                body = (r.get("text") or "").strip()
                if not body:
                    continue
                who = "user" if r.get("role") == "prompter" else "assistant"
                texts.append(("teacher:oasst", f"\n{who}: {body}\n"[:1100]))
                kept += 1
        except Exception as e:
            with TEACHER["lock"]:
                TEACHER["errors"]["oasst"] = str(e)[:120]
            print(f"[teacher] oasst failed: {e}", flush=True)
        # Live free-model teacher, at most hourly per instance.
        if time.time() - last_live >= 3600:
            last_live = time.time()
            live = openrouter_teacher()
            if live:
                texts.insert(0, ("teacher:openrouter-free", "\n" + live + "\n"))
                with TEACHER["lock"]:
                    TEACHER["live_items"] += 1
        for label, text in texts:
            if budget <= 0:
                break
            budget -= len(text)
            brain = BRAINS[turn % len(BRAINS)]; turn += 1
            n = learn_text(brain, text, label, priority=True)
            with TEACHER["lock"]:
                TEACHER["items_learned"] += 1; TEACHER["chars_learned"] += n
            print(f"[teacher] {label} -> brain{brain.seed} "
                  f"items={TEACHER['items_learned']} total={total_steps()}", flush=True)
        with TEACHER["lock"]:
            TEACHER["cycles"] += 1; TEACHER["last_unix"] = int(time.time())
        time.sleep(every)

def learner_one(brain, start_book):
    chunk = min(250, int(os.environ.get("LEARN_CHUNK", "250")))
    bi = start_book + INSTANCE_SHIFT
    while True:
        gid, title = BOOKS[bi % len(BOOKS)]; bi += len(BRAINS)
        try: text = fetch_book(gid)
        except Exception as e:
            print("fetch failed", title, e, flush=True); time.sleep(60); continue
        brain.book = title; brain.source = f"book:{title}"
        ids = [sym_id(c) for c in text]
        pos = brain.offset % max(1, len(ids) - chunk - 2) if brain.offset else 0
        while pos + chunk < len(ids):
            with brain.lock:
                for k in range(pos, pos + chunk):
                    brain.learn_char(ids[k], ids[k + 1])
                brain.offset = pos + chunk
            print(f"[brain{brain.seed}] {title} @{pos} steps={brain.steps} total={total_steps()} acc={brain.correct/max(1,brain.steps):.4f}", flush=True)
            pos += chunk; time.sleep(0.2)
            while FEED["active"]: time.sleep(0.5)  # fresh feed first
        brain.offset = 0

def committer():
    commit_every = int(os.environ.get("COMMIT_EVERY_SEC", "900"))
    # A state commit pushes to main, which redeploys both Render
    # services. Committing 30s after wake therefore looped restarts
    # and feed items never finished. First commit waits a full cycle.
    BRAIN.last_commit = time.time()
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
    threading.Thread(target=feed_learner, daemon=True).start()
    threading.Thread(target=teacher_learner, daemon=True).start()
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
            fs = feed_summary(); ts = teacher_summary()
            self.send_json({"ok": True, "steps": total_steps(), "reservoirs": len(BRAINS), "quantum": "qpair+qborn", "dim": DIM, "books": [b.book for b in BRAINS], "book_count": len(BOOKS), "sources": [b.source for b in BRAINS], "feed_items_learned": fs["items_learned"], "feed_polls": fs["polls"], "feeds": fs["feeds"], "teacher_items_learned": ts["items_learned"], "teacher_chars_learned": ts["chars_learned"], "teacher_live_configured": ts["live_configured"], "teacher": ts["sources"]})
        elif u.path == "/state":
            st={"reservoirs":len(BRAINS),"steps":total_steps(),"feed":feed_summary(),"teacher":teacher_summary(),
            "book_count":len(BOOKS),"feed_licences":{**{f[0]:f[2] for f in FEEDS}, **dict(EXTRA_SOURCES)},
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
