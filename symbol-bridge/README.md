# Phase Symbol Bridge — symbols <-> phases

Americo's missing piece, built 2026-12-29: *"We need something that
turns symbols into phases right? And phases into symbols."*
Head start same night: bigger, stronger, fed real literature.

## How it works

- **Encode (symbol -> phases):** every character owns a phasor codebook
  pattern — one phase per oscillator (**512 oscillators**), deterministic
  hash, unit magnitude. Pair and trigram tokens get their own phasor
  patterns too, injected at 0.7 / 0.5 strength: multi-symbol tokens in
  phase space. The reservoir rotates, decays, hears its ring neighbour
  (golden-angle phase shift) and soft-clamps.
- **Features:** reservoir phasors, the current symbol's pattern,
  **z² phase-doubled features**, and **AERA Quantum qpair+qborn
  features** (2026-12-29): tensor-product pair terms z_i·z_j and
  z_i·conj(z_j) for paired oscillators (i, i+n/2) — phase sum and
  difference, entanglement-style cross terms — plus Born-rule
  probabilities |z_i|². From Americo's CTT Quantum Engine / AERA
  Quantum gate set (h/s/t/cnot/Bell), classical simulation only:
  no quantum hardware, no speedup claim. Hadamard interference
  features measured as a null control; controlled-phase entangling
  coupling in the dynamics is implemented (`QENT`) but mixed.
- **Decode (phases -> symbol):** a ridge readout (closed form, CPU, no
  backprop, no GPU) scores all 70 symbols for "next character". A second
  decoder builds the predicted phasor pattern and reads the nearest
  codebook symbol back out of phase space — agrees with the readout
  97.6% of the time.

Std-only Rust, zero dependencies, tests 7/7.

## Real material (licence-clean)

3,408,681 characters of literature (`corpus/SOURCES.md`,
`corpus/build_literature.py`): Project Gutenberg public-domain classics
— Austen, Melville, Shelley, Conan Doyle, Dickens, Conrad, Joyce,
Carroll, Fitzgerald (Gatsby, public domain in the USA) — plus Americo's
own modern books: *The Secret Route*, *The Lion of the Sea*, Salazar,
Delgado (Portuguese), Liburu Zaharra, Hesiod compilation. No pirated
modern copyrighted text; CC-NC works deliberately excluded because
Phase Forge is commercial. His manuscripts are not redistributed in
this repo; only the builder and manifest are.

## Measured (held-out, never trained on)

Aegis docs + Rust code, contiguous test slice (21,015 chars):

| model | next-char top-1 |
|---|---|
| 2-gram | 0.2960 |
| 3-gram | 0.4179 |
| Phase Symbol Bridge v3 (512 osc, z², pair/trigram tokens) | 0.5197 (top-5 0.7662) |
| 4-gram | 0.5344 |
| **v4 + AERA Quantum qpair+qborn** | **0.5506** (top-5 0.7788, val 0.5452) |
| 5-gram | 0.5737 |
| v1 bridge (128 osc) | 0.3605 |

Literature, held-out chunks (330,000 chars), readout sampled every
25th character across 3.08M training chars:

| model | next-char top-1 |
|---|---|
| 2-gram | 0.2607 |
| 3-gram | 0.3703 |
| **Phase bridge, literature-trained** | **0.4397** (top-5 0.7689) |
| 4-gram | 0.4699 |
| 5-gram | 0.5420 |

Cross-domain honesty: literature model on Aegis test 0.2599; Aegis
model on literature test 0.2763. Domains do not transfer for free.
Adding 200k chars of Salazar alone to Aegis training *hurt* (val
0.4803 -> 0.4157, domain shift) — that is why the final webpage brain
trains on Aegis + all literature together, strided.

Winner: n=512, alpha=2.0, decay_scale=0.75, augment, square,
pair_tri, quantum=qpair+qborn, lambda=10. Quantum screen (half train
rows) and full confirmation in `RESULTS-quantum.txt`: qpair alone
+2.9 val points, qborn +1.9, together +4.4 val / +3.1 test. Sweep: 128 osc 0.3620 val -> 256 0.4065 ->
256+z² 0.4381 -> 384+z² 0.4804 -> 512+z² 0.4919 -> 512+z²+tokens
0.5014 val. Scaling and phase-doubling both pay; still improving.

Generation is honest gibberish with real word fragments. It has
learned letter rhythms, not meaning. It cannot talk or code — yet.

## Daily Render -> webpage merge (2026-12-29)

The Render brains (128 oscillators, NLMS, four phase keys) cannot be
weight-averaged into the webpage ridge brain, and ensembling their
scores measurably hurt held-out accuracy (43.1% -> 42.7% top-1 on
three held-out Gutenberg books; Render alone 13.5% as served).
So the merge is a diet merge: `retrain_daily.py` retrains the
webpage brain daily at **640 oscillators** (403,270 int8 weights,
phase-sum pair/trigram tokens: token phase = sum of symbol phases)
on Render's full licence-clean diet — 24 Gutenberg books, RSS/API
feeds, Dolly/OpenAssistant teacher dialogue — plus Aegis and
Americo's literature (6,105,194 diet chars, ~98,570 readout rows,
first run). Held-out books top-1 **44.2%** (previous 512 brain
43.1%), held-out dialogue 43.9%. The script regression-guards the
webpage embed and writes `DAILY-REPORT.json`; diet text is cached
locally, never republished. Numbers: `RESULTS-daily-merge.txt`.
The same test found and fixed a Render training/generation
alignment bug in `render/app.py`.

## Webpage

Live typing demo: https://simoesctt.github.io/phase-forge/ — the
embedded int8 readout (403,270 weights, quantum features computed
in JS) is retrained daily as above; codebook regenerates from the
hash; prediction runs in the browser, no server, no GPU.

Run: `cargo test --release && cargo run --release -- --quantum` (quantum benchmark) or `--lit-only`
(full sweep without the flag; both take minutes, CPU only.)

© Americo Simoes / OLYSSIPO. Phase Forge is a flagship phase-AI project, not a store product.
Source-Available Licence: individual evaluation/research open;
commercial use, AI training/deployment, redistribution and Linux-distro
packaging require prior written permission. Gutenberg texts remain public domain as noted.
