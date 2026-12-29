# Phase Forge — The Stack

**Americo Simoes' own quantum phase AI. No warehouse of GPUs.**

This document describes the complete Phase Forge system as it runs
today: what each part does, where it lives, how learning flows between
the parts, what has been measured, and what the honest limits are.
Updated 2026-12-29.

- Live webpage brain: https://simoesctt.github.io/phase-forge/
- Repository (home, memory, measuring instrument):
  https://github.com/SimoesCTT/phase-forge
- Render learner 1: https://phase-forge.onrender.com
- Render learner 2: https://phase-forge-v4h3.onrender.com
- Commercial licensing: amexsimoes@gmail.com (see `LICENSING.md`)

Phase Forge is **not for sale** in any store. It was pulled from
Payhip, itch.io and every other download store on 2026-12-29. This
repository is its home.

**Mandate (Americo, 2026-12-29):** "Pay close attention to this
project because this is the future... personal owned AI on edge
devices.... just as powerful or more powerful than what's in the
market. Phase is the key to this." Phase Forge is therefore built
as personal, owned, edge AI: phase-native, CPU-only, small enough
for a phone/laptop file, learned continuously by its owner — with
accuracy, size and latency all measured, and improvements shipped
only when held-out numbers win.

---

## 1. The idea in one paragraph

Conventional AI stores intelligence in billions of real-valued weights
trained in warehouses of GPUs. A real brain works in phases:
oscillations, synchrony, phase relationships. Phase Forge asks whether
intelligence can live in **phase** instead of bits — a reservoir of
coupled complex oscillators (`z = r e^{iθ}`) that ingest a stream,
synchronise to it, and learn online on an ordinary CPU. There are no
tokens: characters become phases. The reservoir does the mixing for
free; only the readout "ears" (ridge weights) learn. GitHub is the
memory, Render is the body, Kaggle is the weekly GPU burst, and the
webpage is the public face.

## 2. Architecture overview

```
                        ┌─────────────────────────────────────────┐
                        │        GitHub repo (the memory)          │
                        │  SimoesCTT/phase-forge                   │
                        │  code · weights · state      │
                        └──────▲──────────────▲──────────────▲─────┘
                               │ commits      │ continuous merge│ weekly
                               │ state        │ retrain    │ sweep
              ┌────────────────┴───┐  ┌───────┴────────┐  ┌──┴────────────┐
              │ Render learner 1   │  │ Webpage brain  │  │ Kaggle GPU    │
              │ 4 reservoirs       │  │ 640 oscillators│  │ 640/768/1024  │
              │ books+feeds+teacher│  │ 403,270 weights│  │ reservoir     │
              └────────▲───────────┘  │ in-browser JS  │  │ sweep         │
                       │ cross-ping   └────────────────┘  └───────────────┘
              ┌────────┴───────────┐
              │ Render learner 2   │   (weather heartbeat removed)
              │ 4 reservoirs       │   ingests a live stream, learns,
              │ books+feeds+teacher│   commits state back to the repo
              └────────────────────┘
```

Eight parallel brains learn live on Render. Once a day their diet is
merged into a bigger webpage brain. Once a week a Kaggle GPU sweep
tests whether a bigger reservoir earns its place. Everything learned
that matters is committed back to this repo.

## 3. The symbol ↔ phase bridge (the language core)

`symbol-bridge/` — pure Rust, std-only, CPU, no backprop.

- Every character — and pair/trigram tokens — owns a phasor pattern
  (a codebook of phase keys) injected into the reservoir. Token phase
  is the **sum of symbol phases** (phase-sum tokens), which matched
  hash tokens in accuracy and streams far faster.
- Reservoir: **640 coupled complex oscillators** in the current
  webpage brain (grown 128 → 256 → 384 → 512 → 640 as scaling kept
  paying). Alpha 2, decay 0.75.
- Features fed to the readout:
  - the oscillator state `z`,
  - **z² phase-doubled features** (the single biggest early jump),
  - **AERA Quantum qpair+qborn features** (section 4).
- Readout: ridge regression, closed form, threaded, trained on CPU.
  It decodes phase state back into the next symbol. Pattern decode
  agrees with the readout 97.6% of the time.
- The trained readout embedded in the webpage is **403,270 int8
  weights** (dim 5,761), computed in-browser by JavaScript. The whole
  page is ~563 KB. Generation of 160 characters takes ~75 ms in Node
  from the page's own JavaScript.
- Tests: 7/7, including the phase-sum token test.

There are no tokens in the transformer sense and no token-by-token
grinding: characters become phases, the reservoir settles, the readout
decodes.

## 4. AERA Quantum features (qpair + qborn)

Americo's own CTT Quantum Engine (AERA Quantum) is a classical
statevector gate simulator — h/x/y/z/s/t/rx/ry/rz/cnot/swap, Bell
states. It is phase-native and needs **no quantum hardware**. No
quantum speedup is claimed.

Four primitives were integrated behind flags and measured:

| Primitive | What it is | Result |
| :--- | :--- | :--- |
| **qpair** | Tensor-product pair terms `z_i·z_j` and `z_i·conj(z_j)` for paired oscillators — phase sum/difference, entanglement-style coupling | Helped |
| **qborn** | Born-rule probabilities `\|z\|²` | Helped |
| **qhad** | Hadamard interference | Measured null, as linear theory predicts |
| **qent** | Controlled-phase entangling coupling in the dynamics | Mixed; full combination slightly worse |

Winner: **qpair+qborn**. Full confirmation on held-out Aegis text:
validation 50.14% → **54.52%**, test 51.97% → **55.06% top-1,
77.88% top-5** (+3.1 test points). That beats a 4-gram baseline
(53.44%) and closes on a 5-gram (57.37%). See
`symbol-bridge/RESULTS-quantum.txt`.

## 5. The webpage brain

`docs/index.html`, served at https://simoesctt.github.io/phase-forge/

- Interactive signal demo plus symbol-bridge typing/generation demo.
- Current brain: **640 oscillators, 403,270 int8 weights**, retrained
  daily (section 8). JavaScript computes qpair+qborn in-browser.
- Live counters fetch both Render `/health` endpoints: Render 1 steps,
  Render 2 steps, eight parallel brains, combined steps, plus GitHub
  heartbeat data.
- Generation today is real words and dialogue shape amid gibberish —
  e.g. "hello my friender had been to the search a canary a blocking…"
  It is not talking yet. Repetitions ("and and and") are attractor
  loops, normal at this stage.

## 6. Render learners ×2 (the live body)

`render/` — Python service on two free Render accounts, Singapore.

- Learner 1: https://phase-forge.onrender.com
- Learner 2: https://phase-forge-v4h3.onrender.com
- Endpoints: `/`, `/health`, `/state`, `/predict?text=…`,
  `/generate?text=…` (CORS open for the webpage counters).
- Each learner runs **four reservoirs in parallel** (different phase
  keys, merged mean readout), quantum qpair+qborn, 640-dim readout.
  Eight brains total. Hostname-sharded so the two learners read
  different books first.
- Learner 1 commits weights/state to GitHub (`render/state.json`)
  about every 15 minutes. Learner 2 has no GitHub token: it learns and
  stays awake but does not commit. Only learner 1 writes memory.
- Keepalive: a GitHub Actions workflow pings learner 1 every
  10 minutes; the two learners cross-ping each other every 10 minutes,
  so both stay awake on free tiers.
- Free-tier honesty: 0.1 CPU each. `/generate` can time out under
  learner load; `/health` and `/predict` respond. Diversity, not raw
  speed, is what the parallelism buys (local benchmark: single brain
  14.76% vs 4-brain ensemble 16.01% held-out at 5k steps).
- A Render alignment bug (scoring before stepping the current symbol)
  was found by measurement and fixed 2026-12-29; both learners run
  the fixed code.

## 7. The diet: books, feeds, crawlers, teacher

Everything Phase Forge learns from is **licence-clean**. No pirated
text, no stolen weights. Commercial corpora are replaced with
licence-clean equivalents.

**Books — 600 Project Gutenberg public-domain titles** (widened
2026-12-30 from 24, which the learners were rereading in a loop).
The catalogue was generated from Gutenberg's own `pg_catalog.csv`:
English fiction/drama, every author died ≤1930, duplicate editions
removed, stride-sampled for variety; the original 24 (dialogue plays
*The Importance of Being Earnest*, *Pygmalion*, *Romeo and Juliet*,
Austen, Brontë, Wilde, Wells, Twain, Alcott, Stevenson, Dickens)
are appended last and seeded as already read. Held-out benchmark
books (*Northanger Abbey*, *A Tale of Two Cities*, *Oliver Twist*)
are excluded. **No-repeat logic:** the 8 brains (2 Renders × 4) each
own a deterministic shard of the catalogue and do not repeat a book
until their shard is exhausted; read book IDs and per-brain catalogue
cursors persist in the GitHub state commit. Honest limit: Render 2
has no GitHub token, so on redeploy it reloads Render 1's read set
and resumes its own shard from a step-derived cursor — it may re-read
part of its shard, never the original 24. `/health` reports
`book_count` and `books_read`. The daily merge also
trains on Americo's own books (*The Secret Route*, *Lion of the Sea*,
Salazar, Delgado in Portuguese, *Liburu Zaharra*, Hesiod compilation)
and his Aegis docs/code. Manuscripts are learned from, never
redistributed — only a manifest/builder is in the repo
(`symbol-bridge/corpus/SOURCES.md`).

**Feeds/crawlers — 14 licence-clean sources**, polled every
30 minutes, **new items only**, deduped by hash (hashes persist in
the committed state, so it never relearns the same feed on repeat):

- NASA Science, NASA Technology, NIST News, NIST IT (US-government
  public domain)
- PLOS ONE, PLOS Computational Biology, eLife (CC BY)
- Rust Blog, Stack Overflow rust/python/machine-learning tag feeds
- Wikipedia featured/most-read/on-this-day (CC BY-SA, via Wikimedia)
- CC-BY AI papers via OpenAlex licence filtering and Europe PMC
  open-access `LICENSE:"cc by"` (arXiv excluded: robots-disallowed
  API, mixed per-paper licences)
- Americo's own Aegis, Phase Forge and UniC READMEs, relearned only
  when changed

`robots.txt` is checked and cached per host before every fetch;
explicit disallow is honoured and recorded in `/state`. Per-poll
character budgets and feed priority stop fresh items being starved on
0.1 CPU.

**Teacher / distillation** — text-level distillation: teacher words,
not logits or weights.

- Layer 1 (live, no key): every 10 minutes each learner streams
  licence-clean dialogue from Hugging Face — **Dolly-15k**
  (CC BY-SA-3.0) and **OpenAssistant oasst1** (Apache-2.0, English
  human dialogue only) — formatted as `user:` / `assistant:` turns,
  learned round-robin across the four brains. Offsets persist and
  advance; the two learners read different rows.
- Layer 2 (optional, not configured): a free OpenRouter model can
  supply one short teaching dialogue per hour per learner if
  `OPENROUTER_API_KEY` is set, capped under the free tier, with a
  no-payment guard that refuses any non-`:free` model before a
  request is made.
- The teacher is deliberately **not** Finch and not any commercial
  model's weights. It teaches conversation shape and vocabulary; it
  does not by itself make Phase Forge talk.

## 8. Continuous merge (Render → webpage, all day) + daily retrain

**Continuous merge (2026-12-30, Americo's design point: one brain,
merging instantly all day long).** Each Render learner serves
`/weights`: its four brains' readouts, int8-quantised, ~239 KB. The
webpage fetches both hosts' `/weights` on load and every 60 seconds,
runs those exact 8 brains locally in JavaScript, and blends their
scores with the embedded 640-oscillator ridge brain on every
character: `0.70·z(embedded) + 0.30·z(Render ensemble)`. Webpage
generation therefore reflects current Render learning within a
minute. If Render is unreachable the page falls back to the embedded
brain alone and says so in the merge-status line (live steps merged,
last sync, blend weight, embedded-brain date).

Measured 2026-12-30 on held-out books/dialogue never trained on
(8,000 scored positions each, int8 weights as served): embedded
alone books **45.94% top-1 / 75.22% top-5**, Render 1 alone 37.43%,
Render 2 alone 37.02%, both Renders 37.63% — the Render brains are
far stronger than the 13.5% ensemble measured 2026-12-29 before the
alignment fix and ~84M steps each. Merged at weight 0.30: books
**46.29% / 76.83%**, dialogue 43.01% → **43.18%**. Weight 0.50
regresses (45.20%), so 0.30 is the shipped, measured-safe weight.
Full table: `symbol-bridge/RESULTS-continuous-merge.txt`.

**Anti-loop decoding (2026-12-30).** Webpage generation previously
sampled near-greedily (top-5, temperature 0.15 over blended scores),
which locked it into attractor loops ("content in the content…
said the said…"). Default generation now uses temperature 0.7
sampling over the top-8 blended scores with repetition penalties in
z-score units. First version: recently used content words (≥4 letters,
stopwords exempt, last 120 chars) ×2.0 and recent character trigrams
(last 100 chars) ×1.0 — unique-word ratio 0.22 → 0.67, repeated words
78% → 33%, longest repeated word n-gram 6.8 → 1.7. Loops still
recurred ("content"/"prover", space runs), so the penalties were
strengthened the same day after a sweep on live weights (4 prompts ×
10 seeds, 160 chars): content words ×6.0 over the last 300 chars with
repeated-word prefixes penalised from 2 letters, character trigrams
×2.0 over the last 160 chars, space-after-space ×6.0. Result:
unique-word ratio **0.83**, repeated words **17%**, longest repeated
word n-gram **0.2**, space runs eliminated, vowel-less words ~2.7%
(no letter-gibberish collapse). Stronger trigram penalties (×2.5–3)
cut repetition to 11–14% but mangled words, so ×2.0 is the shipped
balance; repetition is reduced, not eliminated. A page toggle
restores the old decoding and an optional seed makes generation
reproducible. Decoding affects generation only — held-out
next-character accuracy is unchanged and the top-5 display still
shows raw blended scores. Still not chat: real words and dialogue
shape amid fragments.

Honest limits: this is score-level consolidation of two architectures
(embedded ridge brain + live NLMS Render brains), not yet a single
unified readout trained end-to-end. The Render contribution is real
but modest (+0.35 points books). Unifying the feature map so Render
online learning updates the very readout the webpage embeds remains
the follow-on, gated on the Kaggle 1,280–1,536 scale verdict.

**Daily retrain (embedded brain refresh).**
`symbol-bridge/retrain_daily.py`, run daily at **17:22 SGT** by the
`phase-forge-daily` scheduled job, fully autonomous. It retrains the
embedded webpage brain on the licence-clean diet: both Render
`/health` + `/state`, a rotating 48-book subset of the 600-title
catalogue (full cycle ~12 days), fresh feed items, and teacher rows
with day-advanced offsets; regression-guards the embed (a >2-point
held-out drop blocks embedding); writes
`symbol-bridge/DAILY-REPORT.json` and pushes.

First diet-merge result (2026-12-29): held-out books **44.15% top-1**
vs 43.13% for the previous 512 brain; held-out teacher dialogue
43.86% top-1. See `symbol-bridge/RESULTS-daily-merge.txt`.

## 9. Kaggle: daily retrain + weekly scale sweep

Approved 2026-12-29 instead of a third Render account; Americo chose
2026-12-30: **daily Kaggle retrain, weekly scale sweep**. Kaggle is
burst training, not a 24/7 learner — sessions die, there is no
persistent server — so it does the one job GPU actually helps with:
the big ridge solves and reservoir sweeps. Free quota ~30 GPU
hours/week; queue waits can be hours and are reported honestly.

- **Daily cron `phase-forge-kaggle-daily`, ~03:24 SGT**, autonomous.
  Private GPU kernel `americosimoes/phase-forge-daily-retrain`
  retrains the fresh-system webpage brain (n=640, readout flag 915 =
  qpair+qpair2+qborn + sampled triples/quadruples/quintuples) on the
  widened diet: rotating 48 of the 600-title Gutenberg catalogue,
  licence-clean feeds, Dolly/OpenAssistant teacher dialogue. Ridge:
  float64 Gram accumulation, lambda scaled to the Gram diagonal
  mean, f32 Cholesky solve with jitter recorded (f64 Cholesky at
  dim ~19k is infeasible on a T4). Outputs `daily-results.json` +
  `weights.json`. Held-out Northanger Abbey / A Tale of Two Cities /
  Oliver Twist are never in the diet.
- **Regression guard:** Kaggle weights embed into the webpage only
  if held-out char top-1 (export lambda_rel=0.0005) beats the
  current fresh embedded baseline in
  `symbol-bridge/DAILY-REPORT.json`; otherwise report-only, webpage
  unchanged. If the baseline is still null, report-only and record
  the score as baseline candidate.
- **Weekly cron `phase-forge-kaggle-weekly`, Sundays ~03:24 SGT**,
  autonomous. Private GPU kernel
  `americosimoes/phase-forge-weekly-sweep` runs the same fresh-system
  pipeline at reservoir sizes **1024 / 1280 / 1536** (flag 915) and
  writes `sweep-results.json`. A larger size replaces n=640 only if
  it beats the daily baseline on both held-out char top-1 and cloze.
- Kernels are pushed/waited/downloaded via the custom.kaggle
  connector credential (`~/workspace/phase-forge-kaggle-daily/`);
  no `~/.kaggle/kaggle.json` needed. First daily run pushed
  2026-12-30, queued behind the grok-scale kernel.

The live learners gain nothing from GPU — phases already run cheap.
Kaggle buys faster scaling experiments: bigger reservoirs and more
higher-order phase terms tested in hours instead of overnight CPU.


## 10. GitHub memory (weather heartbeat removed 2026-12-30)

- Removed on Americo's order: the Singapore-weather heartbeat
  workflow/code/state are deleted from repo head (history only).
  Workflow-file deletion may be blocked by token scope; if
  `.github/workflows/heartbeat.yml` remains, it is inert without
  `heartbeat/` code and must be deleted by a workflow-scoped token.
- GitHub remains the memory: Render 1 (SimoesCTT account) commits
  learner state to `render/state.json`; Render 2 (sudoavenzoar
  account, no token) learns in parallel and does not commit.
- Fresh brain reset 2026-12-30: state/weights/steps cleared,
  triples+quadruples+quintuples readout (Render dim 3640 at
  250 sampled tuples/order for free-tier CPU; embedded flag 915).

## 11. Signal core (heritage, still measured)

The original pure-Rust phase-domain prototype: 64-phasor reservoir,
gamma/Riemann-zero-mapped frequencies, CPU single-thread, 10 seeds,
normalised RMSE:

- Mackey–Glass **0.0037** vs tanh echo-state network 0.0247
- Lorenz-x **0.0160** vs 0.0447
- NARMA-10 **0.4113** vs 0.5231
- Synthetic anomaly detection 93.6% at 4.9% false-positive rate
- ≈4.8 million steps/sec; oscillator state 1,024 bytes

Workspace crates: `phase-core` (complex tensors), `phase-autodiff`
(Wirtinger calculus), `phase-layers` (ModReLU), `phase-infer`
(phase-locking-value inference), `phase-bridge` (telemetry),
`phase-train`. Synthetic one-step tasks; no sensor/LLM/AGI claim.

## 12. Benchmarks so far (held-out, next-character top-1)

| Stage | Result |
| :--- | :--- |
| Bridge v1, 128 osc, Aegis held-out | 36.1% (trigram 41.8%) |
| 512 osc + z² + tokens, Aegis | 51.97% / 76.62% top-5 |
| + quantum qpair+qborn, Aegis | **55.06% / 77.88% top-5** (4-gram 53.44%, 5-gram 57.37%) |
| Literature held-out 330k, pre-quantum | 43.97% / 76.89% (trigram 37.03%) |
| Daily-merge 640 brain, held-out books | **44.15%** (was 43.13%) |
| Daily-merge 640 brain, held-out dialogue | 43.86% / 73.97% top-5 |

Scaling so far pays: 128 osc 36.2% validation → 256 → 384 → 512+z²+
tokens 50.1% → +quantum 54.5%. Whether it keeps scaling or plateaus
is the open question, decided daily against n-gram baselines, in the
open, with honest numbers. Cross-domain transfer is weak
(literature→Aegis 25.99%) and single-domain training can hurt other
domains — measured, not hidden.

## 13. How to run it

```sh
git clone https://github.com/SimoesCTT/phase-forge.git
cd phase-forge
cargo test --workspace --locked
cd symbol-bridge && cargo test --release
```

Or just open the webpage and type to it:
https://simoesctt.github.io/phase-forge/

Check the live learners:

```sh
curl https://phase-forge.onrender.com/health
curl https://phase-forge-v4h3.onrender.com/health
curl "https://phase-forge.onrender.com/predict?text=hello%20my%20friend"
```

Daily retrain (what the 17:22 SGT job runs):

```sh
python3 symbol-bridge/retrain_daily.py
```

## 14. Licence

Phase Forge Source-Available Licence 1.0 (strengthened 2026-12-29) —
see `LICENSE` and `LICENSING.md`. Not open source, not MIT.
Individual personal evaluation/research is open, including on Linux.
Commercial use, AI training/deployment/distillation, redistribution,
scraping/mirroring, app-store/model-hub listing, and
Linux-distribution packaging (Fedora, Copr, openSUSE/OBS, Debian,
Ubuntu, Arch/AUR) require prior written permission. Weights,
codebooks, learned state and architecture are covered, not just code.
Commercial use is quote-first via amexsimoes@gmail.com. A licence is a
legal hook, not physical clone prevention — stated plainly.

**Copyright © 2026 Americo Simoes (OLYSSIPO / SimoesCTT). All rights
reserved.** Full notice, reservation of rights and dated record:
[`COPYRIGHT.md`](COPYRIGHT.md). No rights are granted by access,
download or viewing the demo; no patent or trademark licence is
implied, and notices must not be removed.

## 15. Honest limits

- **It cannot talk yet.** Generation is word-fragment gibberish with
  dialogue shape. Words may come in weeks if scaling holds; real chat
  is the harder jump and no date is promised.
- It is not an LLM, not AGI, not a code assistant. The model is tiny
  next to billions of transformer weights.
- AERA Quantum is classical simulation. No quantum hardware, no
  quantum speedup.
- Render free tier is 0.1 CPU per learner; generation there can time
  out under load. The webpage brain is the fast face.
- Only Render learner 1 commits state to GitHub; learner 2's learning
  reaches the webpage through the shared diet, not its weights.
- Reservoir/text limits and plateau risk are real. Benchmarks decide,
  daily.

## 16. Roadmap

1. Words, then dialogue, then code — in that order.
2. Quantum literature held-out run; denser literature stride.
   (Multi-offset qpair pairings: shipped 2026-12-29, see below.)
3. Kaggle sweep verdict on 768/1024 oscillators.
4. Rigorous heartbeat benchmark vs persistence, seasonal persistence
   and a matched ESN (TrialGate protocol first, findings before
   public claims).
5. Later, only when the language core is ready: search, code runner
   and memory as tools — search can become its teacher.

---

© Americo Simoes / OLYSSIPO. Phase Forge is Americo's flagship
phase-AI project, maintained and reported daily.

## 17. Multi-offset qpair (2026-12-29, edge mandate)

First improvement under the edge mandate. QPAIR only ever coupled
oscillator `i` with `i+n/2`. **QPAIR2** (quantum flag 16) adds a
second tensor-product pairing at offset `n/4` (rotated pairs
`(i, i+n/4 mod n)`), same phase sum/difference blocks, +2n features.
Screened on Aegis held-out split, train stride 4, lambda 10
(`symbol-bridge/RESULTS-qpair2.txt`, `--screen-qpair2`):

| n | current val/test top-1 | multi-offset val/test top-1 |
|---|---|---|
| 384 | 49.66% / 49.99% | **50.75% / 50.89%** |
| 640 | 50.95% / 51.36% | **51.20% / 52.16%** |

Top-1 rose at both sizes (+0.90 and +0.80 test points); top-5 fell
slightly (~1 point) — stated plainly. Shipped in the daily retrain
(quantum flag 19) and the webpage JS (flag-gated, so the previous
brain kept working until the retrain embedded). Edge cost at 640:
492,870 int8 weights (~493 KB) — still one small file on CPU.
The daily held-out guard remains the final gate on the full diet.

## 18. Combinations are not tokens (2026-12-30, Americo + Grok)

Americo's framing, adopted as stack doctrine: **"we dont have to
read 65 B they are not tokens!"** With 1,024 oscillators there are
523,776 pairs, 178M triples, 45.5B quadruples, 9.3T quintuples —
but those combinations are not discrete tokens sitting in a table
waiting to be enumerated or read one by one. That is the wrong
frame, borrowed from token/parameter counting. In Phase Forge:

- **Continuous phases superpose multi-body terms.** Each oscillator
  carries a continuous phase/amplitude; the joint state is a point
  in a continuous space, and every multi-body phase product
  (z_i·z_j, z_i·z_j·z_k, …) is a function of that one state,
  present implicitly, not stored separately.
- **Dynamics run in parallel.** Coupling, rotation and decay update
  all oscillators at once; interaction coverage comes from the
  dynamics, not from iterating over combinations.
- **The readout is a measurement, not an enumeration.** Readout
  features — qpair offsets, random projections, sampled phase
  products — are macroscopic observables measured on the state,
  like instruments on a physical system. Choosing features is
  choosing what to measure, and the honest test of a measurement
  is incremental held-out gain, not combination counts. No capacity
  claim follows from combinatorics alone; only held-out numbers
  count.

Grok's protocol for choosing measurements, adopted 2026-12-30:
**projection first** (fixed sparse/Gaussian projection 1024→64–128,
then all pairs / z²+qpair on the projected state — each projected
pair implicitly mixes ~a million raw pairs), **then budget-matched
higher-order products** (a few hundred–thousand fixed random
triples, quadruples on a p16 projection) as phase products, because
higher-order features on the raw state explode the ridge matrix.
Americo's amendment, also adopted: raw sampled triples/quadruples
(and quintuples) compete **budget-matched at the same feature
count** against pairs/projection, so the claim is tested, not
obeyed. Every such screen tracks **Gram/ridge condition number**
and **incremental held-out gain** over baseline and over the
projection-pairs arm; **if higher-order products add clean signal,
raise the projection dimension next** (p128/p192), otherwise they
stay opt-in. Results: `symbol-bridge/RESULTS-grok-readout.txt`.

First screen under this protocol (2026-12-30, n=640, 30,785 rows,
budget-matched ~+4k features/arm, lambda 100): baseline cloze
28.92% / char 42.52%; projection p64 pairs 28.83% / 42.28%; raw
sampled triples **29.25% / 41.95%** (semantics up, char down);
offsets, random pairs, raw quadruples and p16 quadruples all worse
on both. Neither projection nor triples beats baseline on both
metrics. On Americo's order the same day ("apply it to Render 1
and 2 and GitHub and webpage; Kaggle we sort after") raw triples
were then **applied live across the whole stack**, semantics-first,
with the char cost stated plainly, and Americo then added
quadruples and quintuples too ("then we can measure"): daily
retrain default quantum 915 (19+QTRI+QQUAD+QQUINT) behind the
held-out regression guard; embedded webpage brain flag 915 with
the new blocks zero-initialised (generation unchanged until the
daily retrain trains them); both Render learners dim 640→12640
(1000 sampled tuples per order, identical hash maths in Rust
learner, Python fallback and webpage JS mirror), old state
migrating losslessly per row with new blocks at exactly zero and
all learned weights/steps preserved, learning online from there.
Quadruples screened 25.83% cloze (lost) and quintuples are
unmeasured; inclusion is Americo's call, measurement follows from
live learning + daily retrain. QPROJ remains an opt-in flag (64).
First live deploy regressed generation (tuple-product magnitudes
swamped NLMS norm/int8 quantisation and poisoned the merge;
embedded zero-init graft itself was proven byte-identical in
generation to flag 19) and saturated Render health. Americo then
ordered a fresh start: learned weights/steps cleared across
Render + GitHub state (old brain preserved in git history),
tuple features scaled by order (0.25/0.125/0.0625) in learner,
Python fallback and JS mirror, duty cycle cut, embedded brain
retrained fresh on the diet at flag 915. Full table, condition numbers and limits:
`symbol-bridge/RESULTS-grok-readout.txt`.
