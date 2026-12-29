# Phase Forge — A phase-based learning system for edge devices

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
giant training run, almost no rent: GitHub is its memory,
Render (free tier) is its body, and this repo is its memory — learned
state is committed back here.

Combinations of oscillators are not tokens to enumerate: the
continuous phase state superposes multi-body terms implicitly, and
the readout measures macroscopic observables of it (projection /
sampled raw triples+quadruples+quintuples applied live stack-wide

## What exists now (measured, 2026-12-29)

- **Symbol ↔ phase bridge** (`symbol-bridge/`): every character — and
  pair/trigram tokens — owns a phasor pattern injected into a
  **640-oscillator** reservoir (daily-retrained, see below) with phase-doubled (z²) features plus
  **AERA Quantum qpair+qborn features** — tensor-product pair terms
  (z_i·z_j, z_i·conj(z_j) for paired oscillators) and Born-rule
  probabilities |z|², from Americo's own CTT Quantum Engine (classical
  simulation; no quantum hardware, no speedup claim); a ridge
  readout (closed form, CPU, no backprop) decodes phase state back into
  the next symbol. Training uses licence-clean literature (Project
  Gutenberg public-domain classics plus Americo's own modern books)
  and his Aegis docs/code.
  - Brain reset, 30 December 2026: learned weights were cleared and
    training was restarted on the higher-order readout. Only
    measurements from the reset onward are reported. Generation is still fragmentary, with real word
    fragments: it has learned letter rhythms, not meaning. It cannot
    talk or code — yet. That is the daily work.
  - **Continuous Render→webpage merge** (2026-12-30): the webpage
    fetches both Render learners' live weights (`/weights`, int8)
    every 60 seconds, runs those exact 8 brains in-browser, and
    blends their scores with the embedded brain on every character
    (z-scored, Render weight 0.30). Generation reflects current
    Render learning within a minute, all day; embedded-only
    fallback if Render is unreachable. The embedded brain itself is
    still merge-retrained every 12 hours (05:22 and 17:22 SGT) on the licence-clean diet —
    rotating 48-book subset of the 600-title public-domain
    catalogue, feeds, teacher dialogue.
- **Parallel reservoirs on Render** (`render/`): four brains learn four
  books in parallel, each in a different phase key, now with the same
  AERA Quantum qpair+qborn features (640-dim readout); prediction merges
  their readouts. Render does the lifting, GitHub keeps what was learned
  (`render/state.json`, committed by the service itself). A keepalive
  workflow pings it every 10 minutes.
- **Signal core:** 64-phasor reservoir with gamma/Riemann-zero-mapped
  frequencies; oscillator state 1,024 bytes.

Whether it keeps scaling or plateaus is the open question, and benchmarks against n-gram baselines decide it —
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
