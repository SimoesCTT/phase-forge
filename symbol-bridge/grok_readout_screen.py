# Copyright © 2026 Americo Simoes (OLYSSIPO / SimoesCTT). All rights reserved.
# Phase Forge Source-Available Licence 1.0 — see LICENSE / COPYRIGHT.md. Not open source.
"""Grok readout screen (2026-12-30): extra offsets, random pairs,
projection-then-all-pairs (Grok's order) PLUS raw sampled triples /
quadruples / quintuples budget-matched (Americo: combinations of
any number; they are not tokens to enumerate -- the phase state
holds them implicitly, readout features are measurements of it).

Input: raw-state dump from `phase-symbol-bridge --semantics
--horizon --n=640 --stride=100 --wordweight=10 --dump-state=PREFIX`.
Every arm is built from identical states/rows. Horizon readout
(8 horizons, wordweight x10), held-out Tale (validation) /
Northanger / Oliver (test), cloze 400/book mean log-softmax T=0.5,
char top1/top5 horizon-1 stride 10. Ridge lambda {10,100} float32
Gram (C panel-dot helper, gram.c) + float32 Cholesky, jitter
escalation recorded. Lambda picked per arm on Tale cloze.
"""
import ctypes, itertools, json, os, subprocess, sys, time
import numpy as np
from scipy.linalg import cholesky, cho_solve, LinAlgError

HERE = os.path.dirname(os.path.abspath(__file__))
PREFIX = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "s640")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "results.json")
ARMS = sys.argv[3].split(",") if len(sys.argv) > 3 else None
N = 640
BOOKS = ["tale", "northanger", "oliver"]
ALPHA = " abcdefghijklmnopqrstuvwxyz0123456789.,;:!?'-()/\n\"_=#*+<>[]{}|&%$@\\`~^"
SEED = 20261230

# ---- C helpers ----
so = os.path.join(HERE, "gram.so")
if not os.path.exists(so):
    subprocess.run(["gcc", "-O3", "-march=native", "-fopenmp", "-shared",
                    "-fPIC", os.path.join(HERE, "gram.c"), "-o", so], check=True)
lib = ctypes.CDLL(so)
F = ctypes.POINTER(ctypes.c_float)
for name, nargs in [("gram_upper", 4), ("cross_gram", 6), ("gemm", 6)]:
    fn = getattr(lib, name)
    fn.argtypes = [F] * 3 + [ctypes.c_int] * (nargs - 3) if name != "gram_upper" else [F, F, ctypes.c_int, ctypes.c_int]
    fn.restype = None

def ptr(a):
    return a.ctypes.data_as(F)

def gram_upper(G, X):
    lib.gram_upper(ptr(G), ptr(np.ascontiguousarray(X, dtype=np.float32)),
                   X.shape[0], X.shape[1])

def cross_gram(C, X, Y):
    lib.cross_gram(ptr(C), ptr(np.ascontiguousarray(X, dtype=np.float32)),
                   ptr(np.ascontiguousarray(Y, dtype=np.float32)),
                   X.shape[0], X.shape[1], Y.shape[1])

lib.chol_upper.argtypes = [F, ctypes.c_int]
lib.chol_upper.restype = ctypes.c_int

def chol_upper(A):
    rc = lib.chol_upper(ptr(np.ascontiguousarray(A, dtype=np.float32)), A.shape[0])
    if rc != 0:
        raise LinAlgError("not positive definite (C chol_upper)")
    return A

def gemm(X, W):
    C = np.empty((X.shape[0], W.shape[1]), dtype=np.float32)
    lib.gemm(ptr(C), ptr(np.ascontiguousarray(X, dtype=np.float32)),
             ptr(np.ascontiguousarray(W, dtype=np.float32)),
             X.shape[0], X.shape[1], W.shape[1])
    return C

# ---- codebook (identical hash to Rust/JS) ----
def codebook():
    sym = np.arange(70, dtype=np.uint32)[:, None]
    osc = np.arange(N, dtype=np.uint32)[None, :]
    h = (sym * np.uint32(0x9E3779B1)) ^ (osc * np.uint32(0x85EBCA6B)) ^ np.uint32(0x27D4EB2F)
    h ^= h >> np.uint32(15); h = h * np.uint32(0x2C1B3C6D)
    h ^= h >> np.uint32(12); h = h * np.uint32(0x297A2D39)
    h ^= h >> np.uint32(15)
    ph = h.astype(np.float64) / 4294967296.0 * 2 * np.pi
    return np.exp(1j * ph).astype(np.complex64)

CODE = codebook()

def load_state(kind, book=None):
    if kind == "train":
        z = np.fromfile(PREFIX + "-train.bin", dtype="<f4")
        sym = np.fromfile(PREFIX + "-sym.bin", dtype=np.uint8)
    else:
        z = np.fromfile(f"{PREFIX}-{kind}-{book}.bin", dtype="<f4")
        sym = np.fromfile(f"{PREFIX}-{kind}-{book}-sym.bin", dtype=np.uint8)
    z = z.reshape(-1, 2 * N)
    return (z[:, :N] + 1j * z[:, N:]).astype(np.complex64), sym

# ---- deterministic arm definitions ----
rng = np.random.default_rng(SEED)
def rand_tuples(k, m):
    out = set()
    while len(out) < m:
        t = tuple(sorted(rng.choice(N, size=k, replace=False).tolist()))
        out.add(t)
    return np.array(sorted(out), dtype=np.int64)

PAIRS = rand_tuples(2, 1000)
TRIPLES = rand_tuples(3, 1000)
QUADS = rand_tuples(4, 1000)
QUINTS = rand_tuples(5, 1000)

def proj_matrix(p):
    r = np.random.default_rng(SEED + p)
    return ((r.standard_normal((p, N)) + 1j * r.standard_normal((p, N)))
            / np.sqrt(2 * N)).astype(np.complex64)

PROJ = {p: proj_matrix(p) for p in (16, 24, 64, 128, 192)}

def pair_blocks(z, idx_a, idx_b):
    a, b = z[:, idx_a], z[:, idx_b]
    s, d = a * b, a * np.conj(b)
    return np.concatenate([s.real, s.imag, d.real, d.imag], axis=1)

def offset_block(z, off):
    half = N // 2
    a = np.arange(half)
    return pair_blocks(z, a, (a + off) % N)

def tuple_block(z, tuples):
    prod = np.ones((z.shape[0], len(tuples)), dtype=np.complex64)
    for k in range(tuples.shape[1]):
        prod *= z[:, tuples[:, k]]
    conj = prod / z[:, tuples[:, -1]] * np.conj(z[:, tuples[:, -1]])
    return np.concatenate([prod.real, prod.imag, conj.real, conj.imag], axis=1)

def proj_pairs_block(z, p, triples=False, quads=False):
    y = z @ PROJ[p].T
    if quads:
        idx = np.array(list(itertools.combinations(range(p), 4)))
        prod = y[:, idx[:, 0]] * y[:, idx[:, 1]] * y[:, idx[:, 2]] * y[:, idx[:, 3]]
        return np.concatenate([prod.real, prod.imag], axis=1)
    if triples:
        idx = np.array(list(itertools.combinations(range(p), 3)))
        prod = y[:, idx[:, 0]] * y[:, idx[:, 1]] * y[:, idx[:, 2]]
        return np.concatenate([prod.real, prod.imag], axis=1)
    idx = np.array(list(itertools.combinations(range(p), 2)))
    prod = y[:, idx[:, 0]] * y[:, idx[:, 1]]
    y2 = y * y
    return np.concatenate([prod.real, prod.imag, y2.real, y2.imag,
                           (y.real ** 2 + y.imag ** 2)], axis=1)

def base_features(z, sym, qpair=True):
    parts = [z.real, z.imag, CODE[sym].real, CODE[sym].imag]
    z2 = z * z
    parts += [z2.real, z2.imag]
    if qpair:
        parts.append(offset_block(z, N // 2))
        parts.append(offset_block(z, N // 4))
    parts.append(z.real ** 2 + z.imag ** 2)
    parts.append(np.ones((z.shape[0], 1), dtype=np.float32))
    return np.concatenate(parts, axis=1).astype(np.float32)

GOLDEN = int(N / 1.618033988749895)  # 395
ARM_DEFS = {
    "baseline":        lambda z, s: base_features(z, s),
    "offsets3":        lambda z, s: np.concatenate([base_features(z, s),
                        offset_block(z, N // 8), offset_block(z, N // 3),
                        offset_block(z, GOLDEN)], axis=1),
    "randpairs1000":   lambda z, s: np.concatenate([base_features(z, s),
                        pair_blocks(z, PAIRS[:, 0], PAIRS[:, 1])], axis=1),
    "p64pairs":        lambda z, s: np.concatenate([base_features(z, s),
                        proj_pairs_block(z, 64)], axis=1),
    "p64pairs-replace": lambda z, s: np.concatenate([base_features(z, s, qpair=False),
                        proj_pairs_block(z, 64)], axis=1),
    "p24triples":      lambda z, s: np.concatenate([base_features(z, s),
                        proj_pairs_block(z, 24, triples=True)], axis=1),
    "p16quads":        lambda z, s: np.concatenate([base_features(z, s),
                        proj_pairs_block(z, 16, quads=True)], axis=1),
    "rawtriples1000":  lambda z, s: np.concatenate([base_features(z, s),
                        tuple_block(z, TRIPLES)], axis=1),
    "rawquads1000":    lambda z, s: np.concatenate([base_features(z, s),
                        tuple_block(z, QUADS)], axis=1),
    "rawquints1000":   lambda z, s: np.concatenate([base_features(z, s),
                        tuple_block(z, QUINTS)], axis=1),
    "p128pairs":       lambda z, s: np.concatenate([base_features(z, s),
                        proj_pairs_block(z, 128)], axis=1),
    "p192pairs":       lambda z, s: np.concatenate([base_features(z, s),
                        proj_pairs_block(z, 192)], axis=1),
}

# ---- data ----
ztr, symtr = load_state("train")
targets = np.fromfile(PREFIX + "-targets.bin", dtype=np.uint8).reshape(-1, 8)
weights = np.fromfile(PREFIX + "-weights.bin", dtype="<f4")
rows = ztr.shape[0]
# outputs: horizon1 all 70 (char), horizons 2..8 letters+space (27) for cloze
OUT_COLS = [(0, c) for c in range(70)] + [(h, c) for h in range(1, 8) for c in range(27)]
Y = np.zeros((rows, len(OUT_COLS)), dtype=np.float32)
for j, (h, c) in enumerate(OUT_COLS):
    Y[:, j] = (targets[:, h] == c)
Yw = Y * weights[:, None]
eval_data = {}
for b in BOOKS:
    zc, sc = load_state("cloze", b)
    cands = [l.rstrip("\n").split("\t") for l in open(f"{PREFIX}-cloze-{b}.txt")]
    zx, sx = load_state("char", b)
    tx = np.fromfile(f"{PREFIX}-char-{b}-targets.bin", dtype=np.uint8)
    eval_data[b] = (zc, sc, cands, zx, sx, tx)
print(f"rows={rows} outputs={len(OUT_COLS)}", flush=True)

def build(fn, z, sym, chunk=4096):
    parts = []
    for i in range(0, z.shape[0], chunk):
        parts.append(fn(z[i:i+chunk], sym[i:i+chunk]).astype(np.float32))
    return np.concatenate(parts, axis=0)

EVAL_CACHE = {}
def evaluate(fn, W, arm_name=None):
    # W columns follow OUT_COLS; rebuild [horizon, sym] score lookup
    res = {}
    for b in BOOKS:
        zc, sc, cands, zx, sx, tx = eval_data[b]
        key = (arm_name, b)
        if key not in EVAL_CACHE:
            EVAL_CACHE[key] = (build(fn, zc, sc), build(fn, zx, sx))
        Xc, Xx = EVAL_CACHE[key]
        S = gemm(Xc, W)
        # score[h][sym] per item
        full = np.full((len(cands), 8, 70), -30.0, dtype=np.float32)
        for j, (h, c) in enumerate(OUT_COLS):
            full[:, h, c] = S[:, j]
        hits = 0
        for i, cs in enumerate(cands):
            scores = []
            for cand in cs:
                chars = (list(cand) + [" "])[:8]  # horizon readout: first 8, as Rust
                ls = []
                for h, ch in enumerate(chars):
                    v = full[i, h] / 0.5
                    ls.append(v[ALPHA.index(ch)] - (v.max() + np.log(np.exp(v - v.max()).sum())))
                scores.append(np.mean(ls))
            hits += int(np.argmax(scores) == 0)
        cs_ = gemm(Xx, W[:, :70])
        top1 = float((cs_.argmax(1) == tx).mean())
        top5 = float(np.mean([tx[i] in np.argpartition(-cs_[i], 5)[:5]
                               for i in range(len(tx))]))
        res[b] = {"cloze": round(hits / len(cands), 4),
                  "char_top1": round(top1, 4), "char_top5": round(top5, 4)}
    res["cloze_avg"] = round(np.mean([res[b]["cloze"] for b in BOOKS]), 4)
    res["cloze_test"] = round(np.mean([res[b]["cloze"] for b in BOOKS[1:]]), 4)
    res["char_top1_avg"] = round(np.mean([res[b]["char_top1"] for b in BOOKS]), 4)
    res["char_top5_avg"] = round(np.mean([res[b]["char_top5"] for b in BOOKS]), 4)
    return res

def condition_estimates(G, chol, lam):
    """lambda_max by power iteration on G; lambda_min of G+lam*I by
    inverse iteration through the Cholesky factor. Estimates, stated
    as such; cond_ridge = (lmax+lam)/(lmin_ridge)."""
    d = G.shape[0]
    rng = np.random.default_rng(SEED)
    v = rng.standard_normal((d, 1)).astype(np.float32)
    v /= np.linalg.norm(v)
    # symmetrize matvec: G holds upper triangle only
    diag = np.diag(G).copy()
    def mv(x):
        return (G @ x + G.T @ x - diag[:, None] * x).astype(np.float32)
    for _ in range(15):
        w = mv(v)
        v = (w / np.linalg.norm(w)).astype(np.float32)
    w = mv(v)
    lmax = float((v.T @ w)[0, 0])
    u = rng.standard_normal((d, 1)).astype(np.float32)
    u /= np.linalg.norm(u)
    for _ in range(15):
        u = cho_solve((chol, False), u)
        u = (u / np.linalg.norm(u)).astype(np.float32)
    Au = cho_solve((chol, False), u)
    lmin_ridge = float(1.0 / (u.T @ Au)[0, 0])
    return {"lambda_max_est": round(lmax, 1),
            "lambda_min_ridge_est": round(lmin_ridge, 3),
            "cond_ridge_est": round((lmax + lam) / max(lmin_ridge, 1e-9), 1),
            "diag_mean": round(float(np.diag(G).mean()), 2)}

results = {}
if os.path.exists(OUT):
    results = json.load(open(OUT))

for name, fn in ARM_DEFS.items():
    if ARMS and name not in ARMS:
        continue
    if name in results and results[name].get("done"):
        print("skip", name, flush=True); continue
    t0 = time.time()
    # dim from a probe chunk
    dim = fn(ztr[:4], symtr[:4]).shape[1]
    print(f"ARM {name} dim={dim} weights={dim*70}", flush=True)
    G = np.zeros((dim, dim), dtype=np.float32)
    XtY = np.zeros((dim, len(OUT_COLS)), dtype=np.float32)
    sw = np.sqrt(weights)
    for i in range(0, rows, 4096):
        X = fn(ztr[i:i+4096], symtr[i:i+4096]).astype(np.float32)
        gram_upper(G, X * sw[i:i+4096, None])
        cross_gram(XtY, X, Yw[i:i+4096])
        print(f"  gram {min(i+4096, rows)}/{rows} {time.time()-t0:.0f}s", flush=True)
    arm = {"dim": int(dim), "weights70": int(dim * 70), "lambda": {}}
    best = None
    for lam in [float(x) for x in os.environ.get("LAMBDAS", "10,100").split(",")]:
        A = G.copy()
        A[np.arange(dim), np.arange(dim)] += lam
        jitter, chol = 0.0, None
        for attempt in range(8):
            try:
                chol = chol_upper(A); break
            except LinAlgError:
                jitter = max(1.0, jitter * 10)
                A[np.arange(dim), np.arange(dim)] += jitter
        if chol is None:
            arm["lambda"][str(lam)] = {"error": "cholesky failed"}
            continue
        W = cho_solve((chol, False), XtY).astype(np.float32)
        res = evaluate(fn, W, name)
        res["lambda_eff"] = lam + jitter
        arm["lambda"][str(lam)] = res
        print(f"  lam={lam} eff={lam+jitter} cloze_avg={res['cloze_avg']} "
              f"tale={res['tale']['cloze']} char={res['char_top1_avg']}/{res['char_top5_avg']} "
              f"{time.time()-t0:.0f}s", flush=True)
        if best is None or res["tale"]["cloze"] > best[1]["tale"]["cloze"]:
            best = (lam, res, chol)
    if best:
        arm["picked_lambda"] = best[0]
        arm["picked"] = best[1]
        arm["condition"] = condition_estimates(G, best[2], best[1]["lambda_eff"])
        print("  condition", arm["condition"], flush=True)
    arm["runtime_s"] = round(time.time() - t0, 1)
    arm["done"] = True
    results[name] = arm
    json.dump(results, open(OUT, "w"), indent=1)
    for b in BOOKS:
        EVAL_CACHE.pop((name, b), None)
    del G, XtY
print("SCREEN DONE", flush=True)
