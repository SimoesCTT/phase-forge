# Phase Forge on Render + GitHub

Americo's design (2026-12-29): Render runs it, GitHub remembers it.

- **Render** (free web service, `plan: free` in `../render.yaml`): the body.
  While awake, `app.py` continuously ingests licence-clean public-domain
  literature (Project Gutenberg), learns online — symbol → phases → symbol,
  128 phasors, NLMS readout only, CPU, no GPU, no backprop — and serves
  `/`, `/health`, `/state`, `/predict?text=…`, `/generate?text=…`.
- **GitHub** (`SimoesCTT/phase-forge`): the memory. Every ~15 minutes the
  service commits its learned state to `render/state.json` (needs the
  `GITHUB_TOKEN` secret set in the Render dashboard; never in code).
  On wake it reloads that state and resumes where it left off.
- **GitHub Actions heartbeat** (hourly): the always-on fallback learner,
  because Render free web services sleep after ~15 minutes without traffic
  and wake in about a minute. Free tier: 750 instance-hours/month shared
  across the workspace, 0.1 CPU / 512 MB. Background workers and cron
  jobs have no free plan, so a free web service + Actions is the design.

Honest scope: next-character prediction on literature. It is learning
letter/word rhythms, not meaning; it cannot talk or code yet. Daily
improvement is scheduled; benchmarks vs n-gram baselines decide progress.

© Americo Simoes / OLYSSIPO. Phase Forge is a flagship phase-AI project, not a store product.
Source-Available Licence: individual evaluation/research open;
commercial use, AI training/deployment, redistribution and Linux-distro
packaging require prior written permission.

## Parallel reservoirs (2026-12-29)
Four reservoirs learn four books in parallel threads, each in a different
phase key (frequency shift + codebook phase offset). Prediction merges
readouts by mean score. State commits all four brains; old single-brain
state loads into brain 0. Honest limit: Python threads share one CPU
(GIL) and Render free is 0.1 CPU, so parallel means diversity/ensemble
and 4x books in flight, not 4x wall-clock speed.

## AERA Quantum qpair+qborn (2026-12-29)
Each brain's readout now uses the same quantum features as the Rust
bridge: tensor-product pair terms and Born-rule |z|² (640-dim readout,
was 256). Old state migrates by zero-padding, so prior learning is
preserved and the new features learn from zero. `/health` reports
`"quantum": "qpair+qborn"`. Classical simulation of Americo's CTT
Quantum Engine primitives; no quantum hardware or speedup claim.
