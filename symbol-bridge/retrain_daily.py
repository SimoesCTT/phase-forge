#!/usr/bin/env python3
# Copyright © 2026 Americo Simoes (OLYSSIPO / SimoesCTT). All rights reserved.
# Phase Forge Source-Available Licence 1.0 — see LICENSE / COPYRIGHT.md. Not open source.
"""Daily Render -> webpage merge for Phase Forge (2026-12-29).

Why a diet merge, not a weight merge: the two Render learners are
128-oscillator NLMS brains in four phase keys; the webpage brain is a
512+ oscillator ridge readout with augment/z^2/pair-trigram features.
Their weights live in different feature spaces and cannot be averaged.
Measured 2026-12-29 on three held-out Gutenberg books (Northanger
Abbey, A Tale of Two Cities, Oliver Twist; 17,940 scored chars):
webpage brain 43.1% next-char top-1, Render ensemble alone 13.5%
as served (22.6% scored pre-step, its old training alignment), and
adding Render scores at weight 0.2 *lowered* the webpage to 42.7%.
So Render's learning merges the honest way: retrain the webpage
brain, bigger, every day, on everything Render ingests — a rotating
48-book subset of the 600-title Gutenberg catalogue (2026-12-30;
full catalogue cycles in ~13 days), the licence-clean RSS/API feeds, and the
Dolly/OpenAssistant distillation-teacher dialogue — plus Aegis and
Americo's literature corpus when present locally.

Licence-clean only, same diet rules as render/app.py (imported here
so the book/feed lists have one source of truth). Fetched diet text
is cached under corpus/daily/ and corpus/heldout/ and is NOT
committed (see .gitignore): CC BY-SA / CC BY feed and teacher text is
learned, not republished. Attributions are in render/README.md.

Usage (from repo root or symbol-bridge/):
    python3 symbol-bridge/retrain_daily.py [--n 640] [--lambda 10]
        [--skip-fetch] [--force] [--no-embed]

Writes weights.json + DAILY-REPORT.json, embeds the new BRIDGE into
../docs/index.html unless held-out accuracy regresses >2 points
against the recorded baseline, and prints generation samples.
No spending, no API keys, CPU only.
"""
import argparse, datetime, importlib.util, json, os, re, subprocess, sys, time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DAILY = os.path.join(HERE, "corpus", "daily")
HELDOUT = os.path.join(HERE, "corpus", "heldout")
RENDERS = ["https://phase-forge.onrender.com",
           "https://phase-forge-v4h3.onrender.com"]
# Held-out books: excluded from the 600-book catalogue and literature corpus.
HELDOUT_BOOKS = [(121, "northanger"), (98, "tale"), (730, "oliver")]


def load_render_app():
    spec = importlib.util.spec_from_file_location(
        "pf_render_app", os.path.join(ROOT, "render", "app.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # creates BRAINS; starts no threads
    return mod


def daily_books(app, doy, count=48):
    """Rotating subset of the widened catalogue (2026-12-30).

    The catalogue's last ORIGINAL_BOOKS entries are the original 24
    (already partly in the literature corpus); rotation runs over the
    new titles so each day's webpage brain reads fresh books, cycling
    the full new catalogue in about 12 days. Held-out books are not in
    the catalogue at all.
    """
    new = app.BOOKS[:-getattr(app, "ORIGINAL_BOOKS", 24)]
    start = (doy * count) % len(new)
    return [new[(start + i) % len(new)] for i in range(count)]


def fetch_json(url, timeout=90):
    req = urllib.request.Request(url, headers={
        "User-Agent": "phase-forge-daily-merge (licence-clean learner)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "ignore"))


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return len(text)


def teacher_text(app, dolly_start, oasst_start, want=400):
    """Dolly + OpenAssistant dialogue, user:/assistant: turns."""
    texts, got = [], {"dolly": 0, "oasst": 0}
    off = dolly_start
    while got["dolly"] < want:
        batch, total = app.hf_rows("databricks/databricks-dolly-15k", off, 100)
        if not batch:
            break
        off = (off + len(batch)) % (total or 15011)
        for r in batch:
            q = (r.get("instruction") or "").strip()
            a = (r.get("response") or "").strip()
            if q and a:
                texts.append(f"\nuser: {q}\nassistant: {a}\n"[:1100])
                got["dolly"] += 1
    off = oasst_start
    scanned = 0
    while got["oasst"] < want and scanned < 20000:
        batch, total = app.hf_rows("OpenAssistant/oasst1", off, 100)
        if not batch:
            break
        off = (off + len(batch)) % (total or 84437)
        scanned += len(batch)
        for r in batch:
            if (r.get("lang") != "en" or r.get("deleted")
                    or r.get("synthetic") or r.get("review_result") is False):
                continue
            body = (r.get("text") or "").strip()
            if not body:
                continue
            who = "user" if r.get("role") == "prompter" else "assistant"
            texts.append(f"\n{who}: {body}\n"[:1100])
            got["oasst"] += 1
            if got["oasst"] >= want:
                break
    return "".join(texts), got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=640)
    ap.add_argument("--lambda", dest="lam", type=float, default=80000.0)  # dual-ridge lambda chosen on train validation 2026-12-30
    # Readout flags (2026-12-30): production default 915 =
    # 19 (qpair+qpair2+qborn) + 128 QTRI + 256 QQUAD + 512 QQUINT
    # sampled raw tuples, applied stack-wide on Americo's order.
    # Screen honesty: triples cloze 29.25 vs 28.92 baseline (char
    # lower), quadruples 25.83 (lost), quintuples unmeasured — see
    # RESULTS-grok-readout.txt. PF_QUANTUM / --quantum can override;
    # the held-out regression guard still decides embedding.
    ap.add_argument("--quantum", type=int,
                    default=int(os.environ.get("PF_QUANTUM", "915")))
    ap.add_argument("--skip-fetch", action="store_true",
                    help="reuse cached corpus/daily + heldout")
    ap.add_argument("--force", action="store_true",
                    help="embed even if held-out regresses")
    ap.add_argument("--no-embed", action="store_true")
    ap.add_argument("--skip-semantics", action="store_true",
                    help="skip auxiliary semantic cloze measurement")
    ap.add_argument("--fetch-only", action="store_true",
                    help="fetch diet + write manifests, do not train")
    args = ap.parse_args()
    t0 = time.time()
    app = load_render_app()
    report = {"date": datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).date().isoformat(), "n": args.n,
              "lambda": args.lam, "quantum": args.quantum,
              "renders": [], "errors": {}}

    # 1. What have the Render learners learned since yesterday?
    for base in RENDERS:
        try:
            h = fetch_json(base + "/health")
            report["renders"].append({
                "url": base, "steps": h.get("steps"),
                "feed_items_learned": h.get("feed_items_learned"),
                "teacher_items_learned": h.get("teacher_items_learned"),
                "teacher_chars_learned": h.get("teacher_chars_learned"),
                "books": h.get("books")})
        except Exception as e:
            report["errors"][base] = str(e)[:160]
    teacher_off = {"dolly_offset": 0, "oasst_offset": 0}
    try:
        st = fetch_json("https://raw.githubusercontent.com/"
                        "SimoesCTT/phase-forge/main/render/state.json")
        report["github_state_steps"] = st.get("steps")
        teacher_off.update(st.get("teacher") or {})
        report["teacher_offsets"] = teacher_off
    except Exception as e:
        report["errors"]["github_state"] = str(e)[:160]

    manifest = []  # (stride, relpath, cap, label)

    def add(stride, path, cap, label):
        if os.path.exists(path) and os.path.getsize(path) > 0:
            manifest.append((stride, os.path.relpath(path, HERE), cap, label))

    # 2. Local corpora (Aegis + Americo literature) when present.
    add(4, os.path.join(HERE, "corpus", "americo.txt"), 10**9, "aegis")
    add(100, os.path.join(HERE, "corpus", "literature-train.txt"), 10**9,
        "literature-train")
    add(100, os.path.join(HERE, "corpus", "literature-test.txt"), 10**9,
        "literature-test")

    if not args.skip_fetch:
        # 3. Rotating catalogue subset (cached; public domain).
        doy = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).timetuple().tm_yday
        todays = daily_books(app, doy)
        report["catalogue_size"] = len(app.BOOKS)
        report["daily_books"] = [t for _g, t in todays]
        for gid, title in todays:
            p = os.path.join(DAILY, f"book-{gid}.txt")
            if not os.path.exists(p):
                try:
                    write(p, app.fetch_book(gid))
                except Exception as e:
                    report["errors"][f"book-{gid}"] = str(e)[:160]
                    continue
            add(400, p, 120000, f"catalogue-book:{title}")
        # 4. Licence-clean feeds + Wikipedia/OpenAlex/EuropePMC + code.
        feed_texts = []
        for name, url, _lic in app.FEEDS:
            try:
                for _guid, title, summary in app.parse_feed(
                        app.fetch_text(url, timeout=45))[:5]:
                    feed_texts.append(f"\n{name}: {title}. {summary}\n"[:1500])
            except Exception as e:
                report["errors"][f"feed:{name}"] = str(e)[:160]
        try:
            for name, _guid, title, summary in app.extra_items():
                feed_texts.append(f"\n{name}: {title}. {summary}\n"[:1500])
        except Exception as e:
            report["errors"]["extra_items"] = str(e)[:160]
        for label, url in app.CODE_TEXTS:
            try:
                feed_texts.append("\n" + app.fetch_text(url, timeout=45)[:20000])
            except Exception as e:
                report["errors"][f"code:{label}"] = str(e)[:160]
        write(os.path.join(DAILY, "feeds.txt"), "".join(feed_texts))
        report["feed_items_fetched"] = len(feed_texts)
        # 5. Distillation-teacher dialogue. Start near Render's offsets,
        #    advanced by day so each daily retrain reads fresh rows.
        doy = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).timetuple().tm_yday
        try:
            txt, got = teacher_text(
                app,
                (teacher_off["dolly_offset"] + doy * 400) % 15011,
                (teacher_off["oasst_offset"] + doy * 4000) % 84437)
            write(os.path.join(DAILY, "teacher.txt"), txt)
            report["teacher_rows"] = got
            # Held-out dialogue: Dolly rows far from the training window.
            htxt, _ = teacher_text(
                app, (teacher_off["dolly_offset"] + 8000) % 15011,
                (teacher_off["oasst_offset"] + 40000) % 84437, want=40)
            write(os.path.join(HELDOUT, "dialogue.txt"), htxt[:80000])
        except Exception as e:
            report["errors"]["teacher"] = str(e)[:160]
        # 6. Held-out books (never trained on).
        for gid, name in HELDOUT_BOOKS:
            p = os.path.join(HELDOUT, f"{name}.txt")
            if not os.path.exists(p):
                try:
                    write(p, app.fetch_book(gid)[:80000])
                except Exception as e:
                    report["errors"][f"heldout-{name}"] = str(e)[:160]
    else:
        doy = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).timetuple().tm_yday
        todays = daily_books(app, doy)
        report["catalogue_size"] = len(app.BOOKS)
        report["daily_books"] = [t for _g, t in todays]
        for gid, title in todays:
            add(400, os.path.join(DAILY, f"book-{gid}.txt"), 120000,
                f"catalogue-book:{title}")

    add(8, os.path.join(DAILY, "feeds.txt"), 60000, "feeds")
    add(10, os.path.join(DAILY, "teacher.txt"), 160000, "teacher-dialogue")
    report["manifest"] = [list(m) for m in manifest]

    mpath = os.path.join(HERE, "corpus", "daily-manifest.tsv")
    write(mpath, "".join(f"{s}\t{p}\t{c}\n" for s, p, c, _ in manifest))
    hpath = os.path.join(HERE, "corpus", "heldout-manifest.tsv")
    held = [(10, os.path.join("corpus", "heldout", f"{name}.txt"))
            for _gid, name in HELDOUT_BOOKS]
    if os.path.exists(os.path.join(HELDOUT, "dialogue.txt")):
        held.append((5, os.path.join("corpus", "heldout", "dialogue.txt")))
    write(hpath, "".join(f"{s}\t{p}\n" for s, p in held))

    if args.fetch_only:
        report["manifest"] = [list(m) for m in manifest]
        write(os.path.join(HERE, "DAILY-REPORT.json"),
              json.dumps(report, indent=1))
        print(json.dumps(report, indent=1)[:3000])
        return 0
    # 7. Train the bigger webpage brain (Rust, phase-sum tokens).
    cargo = os.path.expanduser("~/.cargo/bin/cargo")
    if os.path.exists(cargo):
        subprocess.run([cargo, "build", "--release"], cwd=HERE, check=True)
    binary = os.path.join(HERE, "target", "release", "phase-symbol-bridge")
    cmd = [binary, "--daily", f"--n={args.n}", f"--lambda={args.lam}",
           f"--quantum={args.quantum}"]
    # Dual ridge (2026-12-30): primal XtX at dim 19041 is infeasible
    # scalar; dump feature rows, solve alpha=(XX^T+lambda I)^-1 Y in
    # numpy BLAS (dual_ridge.py), same weights.json format.
    # Keep an evenly spaced 30% of eligible rows (~20k at current diet
    # size): at keep_frac=1 the dual Gram is rows^2 f64 (64,662 rows
    # -> 33GB, measured 2026-12-31) and the solve is infeasible.
    # PF_DUAL_KEEP_FRAC in the environment overrides.
    env = dict(os.environ, PF_DUAL_DUMP="1",
               PF_DUAL_KEEP_FRAC=os.environ.get("PF_DUAL_KEEP_FRAC", "0.3"))
    print("+ PF_DUAL_DUMP=1 PF_DUAL_KEEP_FRAC=" + env["PF_DUAL_KEEP_FRAC"],
          " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, env=env)
    print(proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        return proc.returncode
    dual = [sys.executable, os.path.join(HERE, "dual_ridge.py"),
            "--prefix", "corpus/dual", "--lambda", str(args.lam),
            "--out", "weights.json", "--report", "dual-report.json"]
    print("+", " ".join(dual), flush=True)
    proc2 = subprocess.run(dual, cwd=HERE, capture_output=True, text=True)
    print(proc2.stdout)
    if proc2.returncode != 0:
        print(proc2.stderr, file=sys.stderr)
        return proc2.returncode
    report["train_log"] = proc.stdout.strip().splitlines()
    report["generation"] = [ln for ln in proc.stdout.splitlines()
                            if ln.startswith("[daily sampled]")]

    weights = json.load(open(os.path.join(HERE, "weights.json")))
    report["weights"] = {k: weights.get(k) for k in
                         ("n", "quantum", "diet_chars", "est_train_rows", "lambda",
                          "trained_unix", "heldout")}
    held = weights.get("heldout") or {}
    book_scores = [v[0] for k, v in held.items() if "dialogue" not in k]
    avg = sum(book_scores) / len(book_scores) if book_scores else 0.0
    report["heldout_books_top1_avg"] = round(avg, 4)
    # Fresh-system guard (2026-12-30): no historic baseline. The first
    # measured held-out score becomes the baseline and embeds; later
    # retrains embed only if they beat the recorded baseline, which
    # then advances to the new score.
    prior = {}
    try:
        prior = json.load(open(os.path.join(HERE, "DAILY-REPORT.json")))
    except Exception:
        prior = {}
    baseline = prior.get("baseline_heldout_top1")
    report["baseline_heldout_top1"] = baseline

    # 8. Embed into the webpage unless it regressed.
    embedded = False
    if not args.no_embed:
        if baseline is not None and avg <= baseline and not args.force:
            print(f"REGRESSION GUARD: held-out {avg:.4f} does not beat "
                  f"baseline {baseline:.4f}; not embedding "
                  f"(use --force to override)")
        else:
            page = os.path.join(ROOT, "docs", "index.html")
            html = open(page, encoding="utf-8").read()
            bridge_js = "const BRIDGE = " + json.dumps(weights) + ";\n(function"
            new_html, cnt = re.subn(
                r"const BRIDGE = \{.*?\};\n\(function",
                lambda _m: bridge_js,  # function: no backslash escapes
                html, count=1, flags=re.S)
            if cnt != 1:
                print("ERROR: BRIDGE block not found in docs/index.html")
                return 2
            write(page, new_html)
            embedded = True
            report["page_bytes"] = len(new_html.encode())
            # First score becomes baseline; a beating score advances it.
            report["baseline_heldout_top1"] = round(avg, 4)
    report["embedded"] = embedded
    # Auxiliary semantics measurement (2026-12-30): multi-horizon
    # readout with wordweight x10, semantic cloze on held-out books.
    # Measurement only — production readout changes only if a variant
    # wins both cloze and char held-out. Kaggle daily runs the same
    # horizon/wordweight auxiliary on GPU.
    if not args.skip_semantics:
        try:
            sem = subprocess.run(
                [binary, "--semantics", "--horizon", "--books=all",
                 "--wordweight=10", "--n=384", "--stride=75",
                 f"--quantum={args.quantum}"],
                cwd=HERE, capture_output=True, text=True, timeout=3600)
            lines = [ln for ln in sem.stdout.splitlines()
                     if ln.startswith("SEMANTICS")]
            report["semantics_cloze"] = {
                "horizon": 8, "wordweight": 10, "n": 384,
                "quantum": args.quantum, "lines": lines,
                "rc": sem.returncode}
            for ln in lines:
                print(ln, flush=True)
        except Exception as e:
            report["errors"]["semantics"] = str(e)[:160]
    report["elapsed_sec"] = round(time.time() - t0, 1)
    write(os.path.join(HERE, "DAILY-REPORT.json"),
          json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in
                      ("date", "n", "heldout_books_top1_avg",
                       "baseline_heldout_top1", "embedded",
                       "elapsed_sec")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
