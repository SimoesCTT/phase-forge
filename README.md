# Phase Forge — AI without a warehouse of GPUs

**Copyright © 2026 Americo Simoes (OLYSSIPO / SimoesCTT). All rights reserved.** Source-available, not open source — see [`LICENSE`](LICENSE), [`LICENSING.md`](LICENSING.md) and [`COPYRIGHT.md`](COPYRIGHT.md).

**Phase Forge is Americo Simoes' flagship phase-AI project.** It is no
longer a store product: it has been pulled from Payhip, itch.io and every
other download store. This repository is its home, its memory and its
public measuring instrument.

- **Live webpage / typing demo:** https://simoesctt.github.io/phase-forge/
- **Alive and learning on Render:** https://phase-forge.onrender.com
  (`/health`, `/state`, `/weights`, `/predict?text=…`, `/generate?text=…`)
- **The full stack, documented:** [`STACK.md`](STACK.md) — architecture,
  symbol bridge, quantum features, Render learners, diet, daily merge,
  Kaggle sweep, benchmarks, honest limits.
- **Commercial licensing:** amexsimoes@gmail.com,
  subject "Phase Forge commercial licence" — see `LICENSING.md`.

## The idea

Conventional AI stores intelligence in billions of real-valued weights
trained in warehouses of GPUs. A real brain works in phases:
oscillations, synchrony, phase relationships. Phase Forge asks whether
intelligence can live in **phase** instead of bits — a reservoir of
coupled complex oscillators (`z = r e^{iθ}`) that ingest a stream,
synchronise to it, and learn online on an ordinary CPU. No GPU, no
giant training run, almost no rent: GitHub Actions is its heartbeat,
Render (free tier) is its body, and this repo is its memory — learned
state is committed back here.

Combinations of oscillators are not tokens to enumerate: the
continuous phase state superposes multi-body terms implicitly, and
the readout measures macroscopic observables of it (projection /
sampled raw triples+quadruples+quintuples applied live stack-wide
2026-12-30 — triples cloze 29.25% vs 28.92% baseline (char lower),
quads 25.83%, quints unmeasured; see STACK.md §18).

## What exists now (measured, 2026-12-29)

- **Symbol ↔ phase bridge** (`symbol-bridge/`): every character — and
  pair/trigram tokens — owns a phasor pattern injected into a
  **640-oscillator** reservoir (daily-retrained, see below) with phase-doubled (z²) features plus
  **AERA Quantum qpair+qborn features** — tensor-product pair terms
  (z_i·z_j, z_i·conj(z_j) for paired oscillators) and Born-rule
  probabilities |z|², from Americo's own CTT Quantum Engine (classical
  simulation; no quantum hardware, no speedup claim); a ridge
  readout (closed form, CPU, no backprop) decodes phase state back into
  the next symbol. Trained on 3.4 million characters of licence-clean
  literature (Project Gutenberg public-domain classics plus Americo's
  own modern books) and his Aegis docs/code.
  - Held-out Aegis text: **55.1% next-character top-1, 77.9% top-5**
    with quantum qpair+qborn (52.0% / 76.6% without; validation
    54.5% vs 50.1%) — beats a trigram (41.8%) and a 4-gram (53.4%),
    closing on a 5-gram (57.4%). Hadamard interference features were a
    measured null (linear control); entangling controlled-phase
    coupling alone was mixed. See `symbol-bridge/RESULTS-quantum.txt`.
  - Held-out literature: **44.0% top-1, 76.9% top-5** pre-quantum
    (trigram 37.0%); quantum literature run is next.
  - The whole trained readout embedded in the webpage is 403,270 int8
    weights. Generation is still honest gibberish with real word
    fragments: it has learned letter rhythms, not meaning. It cannot
    talk or code — yet. That is the daily work.
  - **Continuous Render→webpage merge** (2026-12-30): the webpage
    fetches both Render learners' live weights (`/weights`, int8)
    every 60 seconds, runs those exact 8 brains in-browser, and
    blends their scores with the embedded brain on every character
    (z-scored, Render weight 0.30). Measured held-out books:
    embedded 45.94% top-1, Render brains alone 37.63%, merged
    **46.29%**; dialogue 43.01% → 43.18%. Generation reflects
    current Render learning within a minute, all day; embedded-only
    fallback if Render is unreachable. The embedded brain itself is
    still retrained daily (17:22 SGT) on the licence-clean diet —
    rotating 48-book subset of the 600-title public-domain
    catalogue, feeds, teacher dialogue. See
    `symbol-bridge/RESULTS-continuous-merge.txt`.
- **Parallel reservoirs on Render** (`render/`): four brains learn four
  books in parallel, each in a different phase key, now with the same
  AERA Quantum qpair+qborn features (640-dim readout); prediction merges
  their readouts. Render does the lifting, GitHub keeps what was learned
  (`render/state.json`, committed by the service itself). A keepalive
  workflow pings it every 10 minutes.
- **GitHub heartbeat** (`heartbeat/`): an hourly GitHub Actions workflow
  ingests a live stream, learns online, and commits its updated brain
  back into this repository. The repo remembers; the workflow beats.
- **Signal core:** 64-phasor reservoir, gamma/Riemann-zero-mapped
  frequencies, measured CPU single-thread (10 seeds, normalised RMSE):
  Mackey–Glass **0.0037** vs tanh echo-state network 0.0247; Lorenz-x
  **0.0160** vs 0.0447; NARMA-10 **0.4113** vs 0.5231; synthetic anomaly
  detection 93.6% at 4.9% false-positive rate; ≈4.8 million steps/sec;
  oscillator state 1,024 bytes.

Scaling so far pays: 128 oscillators 36.2% validation → 256 → 384 →
512 + z² + tokens 50.1% validation → + quantum qpair+qborn 54.5%.
Whether it keeps scaling or plateaus is the
open question, and benchmarks against n-gram baselines decide it —
daily, in the open, with honest numbers.

## Heritage

Phase Forge began as a pure-Rust phase-domain ML / telemetry prototype
(complex tensor primitives, ModReLU, phase-locking-value anomaly
detection — the workspace crates below). That work is the foundation;
the project itself is now the phase AI above. It is a different project
from the old store listing, and it is not for sale in any store.

| Crate | Responsibility |
| :--- | :--- |
| **`phase-core`** | Complex tensor primitives, polar/Cartesian dual representation |
| **`phase-autodiff`** | Complex backpropagation (Wirtinger calculus) |
| **`phase-layers`** | Complex neural layers, ModReLU |
| **`phase-infer`** | Streaming phase-locking-value inference |
| **`phase-bridge`** | Telemetry ingestion into phase trajectories |
| **`phase-train`** | Training loops on historical data |
| **`symbol-bridge/`** | Symbols ↔ phases language bridge (the flagship path) |
| **`render/`** | Parallel literature-learning service |
| **`heartbeat/`** | Hourly GitHub Actions learning loop |

## Run it

```sh
git clone https://github.com/SimoesCTT/phase-forge.git
cd phase-forge
cargo test --workspace --locked
cd symbol-bridge && cargo test --release
```

Or just open the webpage and type to it:
https://simoesctt.github.io/phase-forge/

## Licence

Phase Forge is a commercial AI system under the Phase Forge
Source-Available Licence 1.0 (strengthened 2026-12-29) — see `LICENSE`
and `LICENSING.md`. It is not open source and not MIT-licensed.
Individual personal evaluation/research is open, including on Linux.
Commercial use, AI training/deployment/distillation, redistribution,
scraping/mirroring, app-store/model-hub listing, and Linux-distribution
packaging (Fedora, Copr, openSUSE/OBS, Debian, Ubuntu, Arch/AUR) require
prior written permission. Weights, codebooks and learned state are
covered, not just code. Phase Forge is not sold through any store; no
store listing or download grants rights beyond the licence.

© 2026 Americo Simoes (OLYSSIPO / SimoesCTT). All rights reserved. See `COPYRIGHT.md`.
