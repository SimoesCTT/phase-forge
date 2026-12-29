# Phase Forge on Render + GitHub

Americo's design (2026-12-29): Render runs it, GitHub remembers it.

- **Render** (free web service, `plan: free` in `../render.yaml`): the body.
  While awake, `app.py` continuously ingests licence-clean public-domain
  literature (Project Gutenberg), learns online — symbol → phases → symbol,
  128 phasors, NLMS readout only, CPU, no GPU, no backprop — and serves
  `/`, `/health`, `/state`, `/weights`, `/predict?text=…`, `/generate?text=…`.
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

## Continuous licence-clean diet (2026-12-29)

Both Render learners (identical code, hostname-sharded book starts so
they do not duplicate each other) now self-feed continuously:

- **Books/dialogue:** 600 Project Gutenberg public-domain titles
  (widened 2026-12-30 from 24, which were being reread in a loop;
  catalogue from Gutenberg's `pg_catalog.csv`: English fiction/drama,
  authors died ≤1930, duplicates removed, held-out benchmark books
  excluded, original 24 appended and seeded as read). Each of the 8
  brains owns a deterministic catalogue shard and does not repeat a
  book until its shard is exhausted; read IDs persist in the state
  commit (Render 2, tokenless, may re-read part of its shard after a
  redeploy). Gutenberg header/footer boilerplate is stripped.
- **RSS/Atom tech+science, polled every 30 min, new items only**
  (seen-item hashes persist in the GitHub state commit; max 10 items
  per feed per poll, text capped, learned in small chunks so HTTP and
  books are not starved on 0.1 CPU):
  NASA Science + NASA Technology and NIST News + NIST Information
  Technology (US-government public domain); PLOS ONE + PLOS
  Computational Biology and eLife (CC BY); Rust Blog (MIT/Apache-2.0);
  Stack Overflow `rust`, `python`, `machine-learning` tag feeds
  (CC BY-SA; attribution: Stack Overflow contributors, via
  stackoverflow.com). Feed text is learned, not republished; source
  names/licences are exposed at `/state`.
- **Code:** Americo's own Aegis / Phase Forge / UniC READMEs from
  GitHub raw, refreshed per poll cycle, learned only when changed.
- **Robots:** `robots.txt` is checked (cached per host) before every
  book/feed/code fetch; explicit disallow is honoured and recorded in
  `/state` feed errors.
- **Excluded on purpose:** arXiv (per-paper licences vary), Hacker
  News and commercial news (copyrighted), CC-NC dialogue datasets,
  Wikinews (closed/read-only 2026). Licence-clean only.

`/health` reports `book_count`, current per-brain `sources`,
`feed_items_learned`, `feed_polls`, and feed names; `/state` adds
licences and per-feed errors. Honest limit: a richer diet improves
patterns/vocabulary; it does not by itself make it talk or code.

### Wikipedia + arXiv-equivalent (same day)
What AI companies feed on, licence-clean cut: **Wikipedia featured**
(CC BY-SA) via `api.wikimedia.org/feed/v1/wikipedia/en/featured/…`
(featured article + most-read extracts + on-this-day; Wikipedia's own
`/w/api.php` and REST featured paths are robots-disallowed, so they
are not used) and **CC-BY AI papers via OpenAlex** (CC0 metadata,
`primary_location.license:cc-by` + AI concept filter, titles +
reconstructed abstracts, polite-pool mailto). arXiv itself stays out:
export API robots-disallowed for this agent and per-paper licences
vary — OpenAlex's CC-BY filter is the clean equivalent. Same dedupe,
budget, priority and robots rules as the RSS feeds.

Plus **Europe PMC CC-BY AI/ML papers** (open-access + `LICENSE:"cc by"` filter, titles + abstracts) as a second paper source.

## Distillation teacher (2026-12-29)

How it is set up — a teacher feeds dialogue all day, $0:

1. **No-key teacher (live by default).** Every 10 minutes each Render
   learner streams a small batch of licence-clean dialogue from the
   Hugging Face datasets-server rows API (free, no key, no payment):
   **Dolly-15k** (Databricks human instruction/response, CC BY-SA-3.0,
   attribution: Databricks, Inc.) and **OpenAssistant oasst1** (human
   dialogue, Apache-2.0; English, non-deleted, non-synthetic rows
   only). Rows are formatted as `user:` / `assistant:` turns so the
   student learns conversation shape, learned round-robin across the
   four brains with feed priority, capped per cycle so books/feeds
   are not starved. Offsets persist in the GitHub state commit; the
   two Renders start at hostname-sharded rows. `/health` reports
   `teacher_items_learned` / `teacher_chars_learned`; `/state` adds
   offsets, cycles and errors.
2. **Optional live free-model teacher.** Create a free OpenRouter
   account (no card), make an API key, set it as `OPENROUTER_API_KEY`
   in each Render service's Environment (never in code). The code
   then asks a free model for one short teaching dialogue per hour
   per instance (rotating topics), ≤48/day across both Renders —
   under OpenRouter's 50/day `:free` cap. **No-payment guard in
   code:** `TEACHER_MODEL` (default `openrouter/free`) must be
   `openrouter/free` or end in `:free`; any paid model id is refused
   before a request is made, and 402/429 just backs off.
3. **Not Hugging Face hosted inference:** free HF accounts no longer
   receive inference credits, so calling a hosted model there would
   require buying credits — deliberately not wired. HF is used for
   what is still free: the dialogue corpora above.

Honest scope: this is text-level distillation — the student learns
from the teacher's words by phase prediction, not from logits or
weights. It teaches dialogue shape and vocabulary; it does not by
itself make Phase Forge talk or reason.

## Alignment fix + continuous webpage merge (2026-12-29/30)

`learn_char` used to score/update before stepping the current
symbol, while `/generate` steps first — measured on held-out books:
22.6% top-1 scored pre-step vs 13.5% as served. Training and
generation now share one alignment (step, then predict/update);
existing weights adapt online.

Continuous merge (2026-12-30): `/weights` serves the four brains'
readouts int8-quantised (~239 KB, read-only). The webpage fetches
both Render hosts every 60 seconds, runs those exact brains
in-browser, and blends scores per character with its embedded ridge
brain (0.70·z(embedded) + 0.30·z(Render ensemble); measured held-out
books 45.94% → 46.29% top-1). The daily diet retrain still refreshes
the embedded brain. See `symbol-bridge/RESULTS-continuous-merge.txt`.

## QTRI/QQUAD/QQUINT tuples applied (2026-12-30)
Both learners' NLMS readout is now dim 12640: the original 640
(z + qpair + qborn) plus 1000 fixed sampled raw triples,
quadruples and quintuples as phase products (+ last-conjugated
variant), identical hash maths in the Rust learner, Python
fallback and webpage continuous-merge mirror. Old state migrates
losslessly per row — every learned weight and step preserved, new
blocks zero-initialised, learning online from there. Screen:
triples cloze 29.25% vs 28.92% baseline (char lower), quadruples
25.83% (lost), quintuples unmeasured — included on Americo's call,
then measured live (symbol-bridge/RESULTS-grok-readout.txt).
