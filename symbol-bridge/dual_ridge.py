#!/usr/bin/env python3
# Copyright © 2026 Americo Simoes (OLYSSIPO / SimoesCTT). All rights reserved.
# Phase Forge Source-Available Licence 1.0 — see LICENSE / COPYRIGHT.md. Not open source.
"""Dual-ridge solver for the Phase Forge symbol bridge (2026-12-30).

Why: at production size (n=640, quantum=915) the readout feature
dimension is 19041, so the primal ridge normal equations are a
19041x19041 matrix and the scalar Rust Cholesky in Readout::fit is
infeasible. The dual form is the same ridge solution, computed the
other way round:

    alpha = (X X^T + lambda I)^-1 Y      (rows x rows)
    W     = X^T alpha                    (dim x n_sym)

with X the dumped train feature rows (PF_DUAL_DUMP=1 in
src/main.rs --daily) and Y one-hot next-symbol targets. With
~20k rows the Gram matrix is 20k x 20k and BLAS does the work
in a few minutes; the primal XtX accumulation would take hours
of scalar code and gigabytes more RAM.

Precision: the Gram matrix, Cholesky factor, alpha and W are
f64. This is not optional at production size: feature row
norm^2 averages ~2.4e5 (the quintuple block dominates), so
lambda=10 is 4e-5 of the Gram diagonal and an f32 Gram matrix
is numerically indefinite -- measured 2026-12-30, f32 blocked
Cholesky failed at row block 4000. The Gram itself is built by
summing f32 BLAS products over 1024-feature chunks into an f64
accumulator, which keeps the fast sgemm path while bounding
accumulation error far below lambda.

Memory: X stays a memmap. The Gram matrix is either held in RAM
as one f64 array and factored in place with LAPACK dpotrf/dpotrs
(via ctypes on the OpenBLAS shipped with the numpy/scipy wheel),
or -- when RAM is tight -- written to a memmap file and factored
with a blocked Cholesky whose working set is a few blocks.
--chol auto picks by available memory. Note the system numpy on
some machines links reference BLAS, which is ~100x slower here;
a manylinux numpy wheel (OpenBLAS) is the fast path.

Lambda is fixed by the caller (production 10, same as the primal
daily mode); it is never tuned on the held-out books. Held-out
rows dumped alongside the train rows are scored with the
quantized int8 weights that actually ship, and the scores are
written into weights.json in the same format the Rust --daily
mode writes, so retrain_daily.py / docs/index.html embedding is
unchanged.

Usage (from symbol-bridge/):
    PF_DUAL_DUMP=1 PF_DUAL_KEEP_FRAC=0.3 \
        ./target/release/phase-symbol-bridge --daily \
        --n=640 --lambda=10 --quantum=915
    python3 dual_ridge.py --prefix corpus/dual --lambda 10
    python3 dual_ridge.py --self-test
"""
import argparse, base64, ctypes, ctypes.util, glob, json, os, sys, time

import numpy as np


def mem_available_bytes():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _openblas():
    """(lib, int_type, symbol) for LAPACK potrf, or (None, None, None)."""
    here = os.path.dirname(os.path.abspath(np.__file__))
    cands = []
    for pat in (os.path.join(here, "..", "numpy.libs", "*openblas*"),
                os.path.join(here, "..", "scipy.libs", "*openblas*"),
                os.path.join(here, ".libs", "*openblas*")):
        cands += sorted(glob.glob(pat))
    found = ctypes.util.find_library("openblas")
    if found:
        cands.append(found)
    for path in cands:
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        for sym, itype in (("dpotrf_64_", ctypes.c_int64),
                           ("scipy_dpotrf_64_", ctypes.c_int64),
                           ("dpotrf_", ctypes.c_int32),
                           ("dpotrf", ctypes.c_int32)):
            if hasattr(lib, sym):
                return lib, itype, sym
    return None, None, None


def _lapack_solve_inplace(G, Y):
    """Solve G A = Y for SPD F-order G (f32 or f64), factoring G
    in place. Returns A (F-order), or None if no LAPACK reachable.
    """
    lib, itype, sym = _openblas()
    if lib is None:
        return None
    suffix = "_64_" if sym.endswith("_64_") else ("_" if sym.endswith("_") else "")
    pre = ("scipy_" if sym.startswith("scipy_") else "") + (
        "d" if G.dtype == np.float64 else "s")
    potrf = getattr(lib, pre + "potrf" + suffix)
    potrs = getattr(lib, pre + "potrs" + suffix)
    n = G.shape[0]
    nrhs = Y.shape[1]
    info = itype(0)
    potrf.argtypes = [ctypes.c_char_p, ctypes.POINTER(itype),
                      ctypes.c_void_p, ctypes.POINTER(itype),
                      ctypes.POINTER(itype)]
    potrf(b"L", ctypes.byref(itype(n)), G.ctypes.data_as(ctypes.c_void_p),
          ctypes.byref(itype(n)), ctypes.byref(info))
    if info.value != 0:
        raise RuntimeError(f"potrf failed, info={info.value}")
    A = np.array(Y, dtype=G.dtype, order="F")
    potrs.argtypes = [ctypes.c_char_p, ctypes.POINTER(itype),
                      ctypes.POINTER(itype), ctypes.c_void_p,
                      ctypes.POINTER(itype), ctypes.c_void_p,
                      ctypes.POINTER(itype), ctypes.POINTER(itype)]
    potrs(b"L", ctypes.byref(itype(n)), ctypes.byref(itype(nrhs)),
          G.ctypes.data_as(ctypes.c_void_p), ctypes.byref(itype(n)),
          A.ctypes.data_as(ctypes.c_void_p), ctypes.byref(itype(n)),
          ctypes.byref(info))
    if info.value != 0:
        raise RuntimeError(f"potrs failed, info={info.value}")
    return A


def blocked_cholesky(G, block=2000, log=lambda *a: print(*a, flush=True)):
    """In-place lower Cholesky of SPD matrix G (memmap or array).

    Only the lower triangle is read or written after each diagonal
    block is factored; diagonal blocks stay symmetric under the
    trailing updates, so np.linalg.cholesky on them is exact.
    Working set is O(block^2 + block * n_rhs), not O(n^2) RAM.
    """
    n = G.shape[0]
    for k in range(0, n, block):
        kb = min(block, n - k)
        diag = np.array(G[k:k + kb, k:k + kb], dtype=G.dtype)
        L11 = np.linalg.cholesky(diag)
        G[k:k + kb, k:k + kb] = L11
        if k + kb >= n:
            break
        # Panel: L21 = A21 @ inv(L11^T).
        inv_l11_t = np.linalg.inv(np.ascontiguousarray(L11.T))
        for i in range(k + kb, n, block):
            ib = min(block, n - i)
            G[i:i + ib, k:k + kb] = (np.array(G[i:i + ib, k:k + kb],
                                              dtype=G.dtype)
                                     @ inv_l11_t)
        # Trailing update, lower blocks only: Aij -= Pi @ Pj^T.
        for i in range(k + kb, n, block):
            ib = min(block, n - i)
            Pi = np.array(G[i:i + ib, k:k + kb], dtype=G.dtype)
            for j in range(k + kb, i + 1, block):
                jb = min(block, n - j)
                Pj = Pi if j == i else np.array(G[j:j + jb, k:k + kb],
                                                dtype=G.dtype)
                G[i:i + ib, j:j + jb] = (np.array(G[i:i + ib, j:j + jb],
                                                  dtype=G.dtype)
                                         - Pi @ Pj.T)
        log(f"  cholesky block {k + kb}/{n}")
    return G


def blocked_solve(L, Y, block=2000):
    """Solve (L L^T) A = Y given lower Cholesky factor L. Y is
    overwritten blockwise and returned as alpha."""
    n = L.shape[0]
    A = np.array(Y, dtype=L.dtype)
    # Forward: L Z = Y.
    for k in range(0, n, block):
        kb = min(block, n - k)
        L11 = np.array(L[k:k + kb, k:k + kb], dtype=L.dtype)
        A[k:k + kb] = np.linalg.inv(L11) @ A[k:k + kb]
        for i in range(k + kb, n, block):
            ib = min(block, n - i)
            A[i:i + ib] -= (np.array(L[i:i + ib, k:k + kb],
                                     dtype=L.dtype) @ A[k:k + kb])
    # Back: L^T A = Z.
    for k in range(n - (n % block or block), -1, -block):
        kb = min(block, n - k)
        L11 = np.array(L[k:k + kb, k:k + kb], dtype=L.dtype)
        acc = A[k:k + kb].copy()
        for j in range(k + kb, n, block):
            jb = min(block, n - j)
            acc -= (np.array(L[j:j + jb, k:k + kb], dtype=L.dtype).T
                    @ A[j:j + jb])
        A[k:k + kb] = np.linalg.inv(np.ascontiguousarray(L11.T)) @ acc
    return A


def compute_gram(X, G, row_block=1024, dim_chunk=1024,
                 log=lambda *a: print(*a, flush=True)):
    """G = X X^T, G f64 (memmap or ndarray), X f32 memmap.

    Products are f32 BLAS over dim_chunk-wide feature slices,
    accumulated into f64 G: fast sgemm, accumulation error far
    below lambda (see module docstring). G must start zeroed.
    """
    rows, dim = X.shape
    t0 = time.time()
    for c in range(0, dim, dim_chunk):
        ce = min(dim, c + dim_chunk)
        Xc = np.ascontiguousarray(X[:, c:ce])
        for i in range(0, rows, row_block):
            j = min(rows, i + row_block)
            G[i:j, :] += Xc[i:j] @ Xc.T
        del Xc
        log(f"  gram features {ce}/{dim} elapsed {time.time() - t0:.1f}s")
    return G


def score_rows(X, targets, W, block=1024):
    """(top1, top5, scored) of readout W on dumped rows."""
    top1 = top5 = 0
    for i in range(0, X.shape[0], block):
        j = min(X.shape[0], i + block)
        scores = np.array(X[i:j], dtype=np.float32) @ W
        t = targets[i:j]
        top1 += int((scores.argmax(axis=1) == t).sum())
        part = np.argpartition(-scores, 5, axis=1)[:, :5]
        top5 += int((part == t[:, None]).any(axis=1).sum())
    n = X.shape[0]
    return top1 / n, top5 / n, n


def solve(prefix, lam, out_path, report_path, chol_mode="auto",
          log=lambda *a: print(*a, flush=True)):
    t0 = time.time()
    meta = json.load(open(prefix + "-meta.json"))
    rows, dim, n_sym = meta["train_rows"], meta["dim"], meta["n_sym"]
    X = np.memmap(prefix + "-train.f32", dtype=np.float32, mode="r",
                  shape=(rows, dim))
    targets = np.fromfile(prefix + "-train.targets.u8", dtype=np.uint8)
    assert len(targets) == rows, (len(targets), rows)
    assert int(targets.max()) < n_sym
    log(f"dual ridge rows={rows} dim={dim} n_sym={n_sym} lambda={lam} "
        f"eligible={meta['eligible_rows']} keep_frac={meta['keep_frac']}")
    Y = np.zeros((rows, n_sym), dtype=np.float64)
    Y[np.arange(rows), targets] = 1.0

    gram_bytes = rows * rows * 8
    avail = mem_available_bytes()
    if chol_mode == "auto":
        chol_mode = ("inplace" if gram_bytes < 0.65 * avail
                     and _openblas()[0] is not None else "blocked")
    log(f"chol mode={chol_mode} gram_bytes={gram_bytes} "
        f"mem_available={avail}")
    phases = {}
    t = time.time()
    if chol_mode == "inplace":
        G = np.zeros((rows, rows), dtype=np.float64, order="F")
        compute_gram(X, G, log=log)
        diag = np.diag(G).copy()
        G[np.diag_indices(rows)] += lam
        phases["gram_sec"] = round(time.time() - t, 1)
        t = time.time()
        alpha = _lapack_solve_inplace(G, Y)
        if alpha is None:
            raise RuntimeError("inplace mode needs LAPACK potrf; "
                               "use --chol blocked")
        del G
    else:
        G = np.memmap(prefix + "-gram.f64", dtype=np.float64, mode="w+",
                      shape=(rows, rows))
        G[:] = 0.0
        compute_gram(X, G, log=log)
        diag = np.array([G[i, i] for i in range(rows)], dtype=np.float64)
        for i in range(rows):
            G[i, i] += lam
        G.flush()
        phases["gram_sec"] = round(time.time() - t, 1)
        t = time.time()
        blocked_cholesky(G, log=log)
        alpha = blocked_solve(G, Y)
        del G
    phases["chol_solve_sec"] = round(time.time() - t, 1)
    alpha = np.ascontiguousarray(alpha, dtype=np.float64)
    log(f"alpha norm={float(np.linalg.norm(alpha)):.3f} "
        f"gram diag mean={float(diag.mean()):.1f} "
        f"min={float(diag.min()):.1f} max={float(diag.max()):.1f}")

    # W = X^T alpha, row blocks over the memmap.
    t = time.time()
    W = np.zeros((dim, n_sym), dtype=np.float64)
    for i in range(0, rows, 2000):
        j = min(rows, i + 2000)
        W += np.array(X[i:j], dtype=np.float64).T @ alpha[i:j]
    phases["weights_sec"] = round(time.time() - t, 1)

    # Residual of the dual system on a train sample, via
    # (X X^T + lam I) alpha = X W + lam alpha (no Gram needed).
    sample = min(2000, rows)
    resid = (np.array(X[:sample], dtype=np.float64) @ W
             + lam * alpha[:sample] - Y[:sample])
    resid_rel = float(np.linalg.norm(resid)
                      / max(np.linalg.norm(Y[:sample]), 1e-12))
    log(f"dual residual rel (first {sample} rows) = {resid_rel:.2e}")

    # Quantize exactly as the Rust --daily mode does.
    scale = float(np.abs(W).max()) / 127.0
    q = np.clip(np.round(W / scale), -127, 127).astype(np.int8)
    Wq = q.astype(np.float32) * np.float32(scale)
    log(f"W max={float(np.abs(W).max()):.6f} scale={scale:.3e} "
        f"nonzero int8={int((q != 0).sum())}/{q.size}")

    heldout = {}
    for h in meta.get("heldout", []):
        hi, hrows = h["index"], h["rows"]
        Xh = np.memmap(f"{prefix}-heldout{hi}.f32", dtype=np.float32,
                       mode="r", shape=(hrows, dim))
        th = np.fromfile(f"{prefix}-heldout{hi}.targets.u8",
                         dtype=np.uint8)
        assert len(th) == hrows
        e1, e5, tot = score_rows(Xh, th, Wq)
        f1, f5, _ = score_rows(Xh, th, W.astype(np.float32))
        heldout[h["path"]] = [round(e1, 4), round(e5, 4), tot]
        log(f"heldout {h['path']} top1 {e1:.4f} top5 {e5:.4f} "
            f"scored {tot} (float W top1 {f1:.4f} top5 {f5:.4f})")
        del Xh
    train_top1, train_top5, _ = score_rows(X[:sample], targets[:sample], Wq)
    log(f"train sample top1 {train_top1:.4f} top5 {train_top5:.4f}")

    weights = {
        "alphabet": meta["alphabet"], "n": meta["n"],
        "alpha": meta["alpha"], "decay_scale": meta["decay_scale"],
        "coupling": meta["coupling"], "augment": meta["augment"],
        "square": meta["square"], "pair_tri": meta["pair_tri"],
        "quantum": meta["quantum"], "phase_tokens": True,
        "scale": scale,
        "weights_b64": base64.b64encode(q.tobytes()).decode(),
        "diet_chars": meta["diet_chars"],
        "est_train_rows": rows,
        "lambda": lam,
        "trained_unix": int(time.time()),
        "heldout": heldout,
        "solver": "dual-ridge",
        "dual_rows": rows,
        "eligible_rows": meta["eligible_rows"],
    }
    with open(out_path, "w") as f:
        json.dump(weights, f)
    report = {
        "solver": "dual-ridge", "rows": rows, "dim": dim,
        "n_sym": n_sym, "lambda": lam, "chol_mode": chol_mode,
        "eligible_rows": meta["eligible_rows"],
        "keep_frac": meta["keep_frac"],
        "diet_chars": meta["diet_chars"],
        "gram_diag_mean": round(float(diag.mean()), 2),
        "alpha_norm": round(float(np.linalg.norm(alpha)), 3),
        "dual_residual_rel_sample": resid_rel,
        "w_max": float(np.abs(W).max()), "scale": scale,
        "nonzero_int8": int((q != 0).sum()), "weights": int(q.size),
        "heldout": heldout,
        "train_sample_top1": round(train_top1, 4),
        "train_sample_top5": round(train_top5, 4),
        "phases": phases,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    if report_path:
        with open(report_path, "w") as f:
            json.dump(report, f, indent=1)
    log(f"wrote {out_path} ({os.path.getsize(out_path)} bytes) "
        f"elapsed {report['elapsed_sec']}s")
    return weights, report



def validate_lambda(prefix, lambdas, val_every=5,
                    log=lambda *a: print(*a, flush=True)):
    """Pick lambda on a validation split taken from the train rows
    only (every val_every-th dumped row; the rest train). The
    held-out books are never used for selection. Returns
    (best_lambda, results) with float-W validation top1/top5 and
    the quantized-W top1 for the shipped int8 format."""
    meta = json.load(open(prefix + "-meta.json"))
    rows, dim, n_sym = meta["train_rows"], meta["dim"], meta["n_sym"]
    X = np.memmap(prefix + "-train.f32", dtype=np.float32, mode="r",
                  shape=(rows, dim))
    targets = np.fromfile(prefix + "-train.targets.u8", dtype=np.uint8)
    val_idx = np.arange(val_every - 1, rows, val_every)
    train_idx = np.array([i for i in range(rows)
                          if i % val_every != val_every - 1])
    log(f"validate split train={len(train_idx)} val={len(val_idx)} "
        f"lambdas={lambdas}")
    # Subset feature rows to a scratch memmap so Gram compute can
    # stream them without holding 1.2GB in RAM.
    Xsub = np.memmap(prefix + "-valtrain.f32", dtype=np.float32,
                     mode="w+", shape=(len(train_idx), dim))
    for i in range(0, len(train_idx), 2000):
        idx = train_idx[i:i + 2000]
        Xsub[i:i + len(idx)] = X[idx]
    Xsub.flush()
    Xval = np.array(X[val_idx], dtype=np.float32)
    tval = targets[val_idx]
    Y = np.zeros((len(train_idx), n_sym), dtype=np.float64)
    Y[np.arange(len(train_idx)), targets[train_idx]] = 1.0
    G = np.zeros((len(train_idx), len(train_idx)), dtype=np.float64,
                 order="F")
    compute_gram(Xsub, G, log=log)
    results = []
    for lam in lambdas:
        t = time.time()
        Gc = np.array(G, order="F")
        Gc[np.diag_indices(len(train_idx))] += lam
        alpha = _lapack_solve_inplace(Gc, Y)
        del Gc
        if alpha is None:
            raise RuntimeError("validate needs LAPACK potrf")
        W = np.zeros((dim, n_sym), dtype=np.float64)
        for i in range(0, len(train_idx), 2000):
            j = min(len(train_idx), i + 2000)
            W += np.array(Xsub[i:j], dtype=np.float64).T @ alpha[i:j]
        e1, e5, _ = score_rows(Xval, tval, W.astype(np.float32))
        scale = float(np.abs(W).max()) / 127.0
        Wq = (np.clip(np.round(W / scale), -127, 127).astype(np.float32)
              * np.float32(scale))
        q1, q5, _ = score_rows(Xval, tval, Wq)
        results.append({"lambda": lam, "val_top1": round(e1, 4),
                        "val_top5": round(e5, 4),
                        "val_top1_quantized": round(q1, 4),
                        "val_top5_quantized": round(q5, 4),
                        "w_max": float(np.abs(W).max())})
        log(f"  lambda={lam:g} val top1 {e1:.4f} top5 {e5:.4f} "
            f"quantized {q1:.4f}/{q5:.4f} elapsed {time.time() - t:.1f}s")
        del W, Wq, alpha
    del G, Xsub, Xval
    best = max(results, key=lambda r: r["val_top1"])
    log(f"validate best lambda={best['lambda']:g} "
        f"val_top1={best['val_top1']:.4f}")
    return best["lambda"], results


def self_test():
    rng = np.random.default_rng(7)
    # Blocked Cholesky/solve vs numpy on an uneven SPD system.
    n = 1234
    A = rng.standard_normal((n, 300), dtype=np.float32)
    G0 = A @ A.T + np.float32(10.0) * np.eye(n, dtype=np.float32)
    Y = rng.standard_normal((n, 5), dtype=np.float32)
    want = np.linalg.solve(G0.astype(np.float64), Y.astype(np.float64))
    G = G0.copy()
    blocked_cholesky(G, block=300, log=lambda *a: None)
    got = blocked_solve(G, Y, block=300)
    err = float(np.abs(got - want).max())
    print(f"blocked chol/solve max err {err:.2e}")
    assert err < 1e-3
    # In-place LAPACK path, when reachable.
    got2 = _lapack_solve_inplace(np.array(G0, order="F"), Y)
    if got2 is None:
        print("lapack inplace unavailable (blocked path only)")
    else:
        err2 = float(np.abs(got2 - want).max())
        print(f"lapack inplace max err {err2:.2e}")
        assert err2 < 1e-3
    # Dual == primal ridge on a small problem.
    rows, dim, nsym, lam = 400, 900, 7, 10.0
    X = rng.standard_normal((rows, dim), dtype=np.float32)
    t = rng.integers(0, nsym, rows)
    Y1 = np.zeros((rows, nsym), dtype=np.float32)
    Y1[np.arange(rows), t] = 1.0
    W_primal = np.linalg.solve(
        X.T @ X + lam * np.eye(dim, dtype=np.float32), X.T @ Y1)
    alpha = np.linalg.solve(
        X @ X.T + lam * np.eye(rows, dtype=np.float32), Y1)
    W_dual = X.T @ alpha
    err3 = float(np.abs(W_primal - W_dual).max())
    print(f"dual vs primal W max err {err3:.2e}")
    assert err3 < 1e-4
    print("self-test ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="corpus/dual")
    ap.add_argument("--lambda", dest="lam", type=float, default=10.0)
    ap.add_argument("--out", default="weights.json")
    ap.add_argument("--report", default="dual-report.json")
    ap.add_argument("--chol", choices=("auto", "inplace", "blocked"),
                    default="auto")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--validate", default="",
                    help="comma-separated lambdas to select from on a "
                         "train-row validation split, then exit")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.validate:
        lambdas = [float(v) for v in args.validate.split(",") if v]
        best, results = validate_lambda(args.prefix, lambdas)
        print(json.dumps({"best_lambda": best, "results": results},
                         indent=1))
        return 0
    solve(args.prefix, args.lam, args.out, args.report, args.chol)
    return 0


if __name__ == "__main__":
    sys.exit(main())
