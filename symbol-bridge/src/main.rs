// Copyright © 2026 Americo Simoes (OLYSSIPO / SimoesCTT). All rights reserved.
// Phase Forge Source-Available Licence 1.0 — see LICENSE / COPYRIGHT.md. Not open source.
//! Phase Symbol Bridge — symbols <-> phases for Phase Forge.
//!
//! Americo's missing piece (2026-12-29): "something that turns symbols
//! into phases, and phases into symbols."
//!
//! Encode: every symbol owns a phasor codebook pattern — one phase per
//! oscillator, deterministic hash, unit magnitude. Feeding a symbol
//! injects its pattern into the reservoir; the reservoir's rotating,
//! decaying, ring-coupled phasors carry the context as phase/amplitude.
//! Decode: a ridge readout (closed form, CPU, no backprop) scores every
//! symbol for "next"; argmax is the prediction. A second decoder builds
//! the predicted phasor pattern (score-weighted codebook sum) and reads
//! the nearest codebook symbol back out of phase space — phases into
//! symbols, literally.
//!
//! Honest scope: next-character prediction on Americo's own text/code.
//! This is a bridge and a measuring instrument, not language
//! understanding, not an LLM, not AGI. Benchmarked against n-gram
//! baselines on a held-out contiguous test slice.

use std::collections::HashMap;
use std::time::Instant;

pub const ALPHABET: &str = " abcdefghijklmnopqrstuvwxyz0123456789.,;:!?'-()/\n\"_=#*+<>[]{}|&%$@\\`~^";
pub fn sym_id(c: char) -> usize {
    let c = c.to_ascii_lowercase();
    ALPHABET.chars().position(|a| a == c).unwrap_or(0)
}
pub fn id_sym(i: usize) -> char { ALPHABET.chars().nth(i).unwrap_or(' ') }
pub fn n_sym() -> usize { ALPHABET.chars().count() }

/// 32-bit avalanche hash — identical in the JS webpage port.
pub fn codebook_phase(sym: usize, osc: usize) -> f64 {
    let mut h: u32 = (sym as u32).wrapping_mul(0x9E3779B1)
        ^ (osc as u32).wrapping_mul(0x85EBCA6B) ^ 0x27D4EB2F;
    h ^= h >> 15; h = h.wrapping_mul(0x2C1B3C6D);
    h ^= h >> 12; h = h.wrapping_mul(0x297A2D39);
    h ^= h >> 15;
    (h as f64 / 4294967296.0) * std::f64::consts::TAU
}

#[derive(Clone, Copy, Debug)]
pub struct Cfg { pub n: usize, pub alpha: f64, pub decay_scale: f64, pub coupling: f64, pub augment: bool, pub square: bool, pub pair_tri: bool, pub quantum: u16, pub phase_tokens: bool }
// AERA Quantum (Americo's CTT Quantum Engine) primitives, classical
// simulation, no quantum hardware / no speedup claim. Bit flags:
// 1 = tensor-product pair terms z_i*z_j and z_i*conj(z_j) for paired
//     oscillators (i, i+n/2): entanglement-style cross-phase features.
// 2 = Born-rule probabilities |z_i|^2.
// 4 = Hadamard interference pair features (z_i+z_j)/sqrt2, (z_i-z_j)/sqrt2
//     (linear control: span is already in z, tests regularisation only).
// 8 = controlled-phase entangling coupling in the dynamics: each paired
//     oscillator's phase is rotated by its partner (CNOT/CZ-style, from
//     the AERA Quantum gate set h/s/t/cnot), applied every step.
pub const QPAIR: u16 = 1; pub const QBORN: u16 = 2; pub const QHAD: u16 = 4; pub const QENT: u16 = 8;
// 16 = multi-offset qpair (2026-12-29, edge mandate): a SECOND tensor-
// product pairing at offset n/4 (rotated pairs (i, i+n/4 mod n),
// i in 0..n/2), same four phase sum/difference blocks as QPAIR.
// QPAIR alone only ever couples oscillator i with i+n/2; the second
// offset lets cross-phase features see a different slice of the ring
// for +2n features. Screened held-out before shipping (--screen-qpair2).
pub const QPAIR2: u16 = 16;
// 32 = multi-hop coupling (2026-12-29, Grok advice): in addition to
// the nearest-neighbour ring coupling, each oscillator also receives
// rotated input from i-n/8 and i-n/4 (different timescale bands:
// index is log-frequency, so these hops couple fast oscillators to
// slow ones), half strength each. Longer effective memory without
// new features or readout size; dynamics only.
pub const QMULTI: u16 = 32;
// 64 = QPROJ (2026-12-30, Americo + Grok): random projection of the
// phase state to 64 dims (fixed deterministic hash matrix, uniform
// entries scaled like a Gaussian projection), then ALL pairs on the
// projected state (phase products Re/Im) + projected z^2 + |y|^2:
// 2016*2 + 128 + 64 = 4224 features. Combinations are not tokens:
// the continuous state superposes multi-body terms implicitly and
// the readout only measures macroscopic observables of it; each
// projected pair implicitly mixes ~n^2 raw oscillator pairs.
// 128/256/512 = QTRI/QQUAD/QQUINT: 1000 fixed sampled raw
// triples/quadruples/quintuples as phase products (+ last-conjugated
// variant), 4000 features each, budget-matched against QPROJ.
// Opt-in flags: production default remains flag 19 unless a screen
// wins held-out (symbol-bridge/RESULTS-grok-readout.txt).
pub const QPROJ: u16 = 64;
pub const QTRI: u16 = 128;
pub const QQUAD: u16 = 256;
pub const QQUINT: u16 = 512;
pub const PROJ_P: usize = 64;
pub const TUPLE_M: usize = 1000;
/// Deterministic hash uniform in [0,1), identical in the JS port.
pub fn hash_uniform(seed: u32, a: usize, b: usize) -> f64 {
    let mut h: u32 = seed ^ (a as u32).wrapping_mul(0x9E3779B1)
        ^ (b as u32).wrapping_mul(0x85EBCA6B);
    h ^= h >> 15; h = h.wrapping_mul(0x2C1B3C6D);
    h ^= h >> 12; h = h.wrapping_mul(0x297A2D39);
    h ^= h >> 15;
    h as f64 / 4294967296.0
}
/// Sampled tuple index: t-th tuple, k-th member, order `ord`.
pub fn tuple_index(t: usize, k: usize, ord: usize, n: usize) -> usize {
    let seed = 0x51AB3u32.wrapping_add((ord as u32) * 0x1000193);
    let mut idx = (hash_uniform(seed, t, k) * n as f64) as usize % n;
    // deterministic de-collision against earlier members
    for kk in 0..k {
        if idx == tuple_index_raw(t, kk, ord, n) { idx = (idx + 1 + k) % n; }
    }
    idx
}
fn tuple_index_raw(t: usize, k: usize, ord: usize, n: usize) -> usize {
    let seed = 0x51AB3u32.wrapping_add((ord as u32) * 0x1000193);
    (hash_uniform(seed, t, k) * n as f64) as usize % n
}
impl Cfg { pub fn dim(&self)->usize{ 2*self.n+1 + if self.augment{2*self.n}else{0} + if self.square{2*self.n}else{0}
    + if self.quantum & QPAIR != 0 {2*self.n} else {0}
    + if self.quantum & QPAIR2 != 0 {2*self.n} else {0}
    + if self.quantum & QBORN != 0 {self.n} else {0}
    + if self.quantum & QHAD != 0 {2*self.n} else {0}
    + if self.quantum & QPROJ != 0 {4224} else {0}
    + if self.quantum & QTRI != 0 {4*TUPLE_M} else {0}
    + if self.quantum & QQUAD != 0 {4*TUPLE_M} else {0}
    + if self.quantum & QQUINT != 0 {4*TUPLE_M} else {0} } }

/// Phasor pattern for a multi-symbol token id (pair/trigram), same hash.
pub fn token_pattern(tok: usize, n: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut r, mut im) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for i in 0..n { let p = codebook_phase(tok, i); r.push(p.cos()); im.push(p.sin()); }
    (r, im)
}
pub struct Bridge {
    pub cfg: Cfg,
    cos_t: Vec<f64>, sin_t: Vec<f64>, decay: Vec<f64>,
    code_r: Vec<Vec<f64>>, code_i: Vec<Vec<f64>>, // [sym][osc]
    zr: Vec<f64>, zi: Vec<f64>, pr: Vec<f64>, pi: Vec<f64>, hist: Vec<usize>, tok_cache: std::collections::HashMap<usize,std::rc::Rc<(Vec<f64>,Vec<f64>)>>,
}
impl Bridge {
    pub fn new(cfg: Cfg) -> Self {
        let (lo, hi) = (0.02f64.ln(), 1.2f64.ln());
        let theta: Vec<f64> = (0..cfg.n)
            .map(|i| (lo + (i as f64 / (cfg.n - 1).max(1) as f64) * (hi - lo)).exp()).collect();
        let decay: Vec<f64> = theta.iter()
            .map(|t| (1.0 - cfg.decay_scale * t).clamp(0.5, 0.995)).collect();
        let (mut code_r, mut code_i) = (Vec::new(), Vec::new());
        for s in 0..n_sym() {
            let (mut r, mut im) = (Vec::new(), Vec::new());
            for i in 0..cfg.n { let p = codebook_phase(s, i); r.push(p.cos()); im.push(p.sin()); }
            code_r.push(r); code_i.push(im);
        }
        Bridge { cfg, cos_t: theta.iter().map(|t| t.cos()).collect(),
            sin_t: theta.iter().map(|t| t.sin()).collect(), decay,
            code_r, code_i, zr: vec![0.0; cfg.n], zi: vec![0.0; cfg.n], pr: vec![0.0; cfg.n], pi: vec![0.0; cfg.n], hist: Vec::new(), tok_cache: std::collections::HashMap::new() }
    }
    pub fn reset(&mut self) { self.zr.iter_mut().for_each(|x| *x = 0.0); self.zi.iter_mut().for_each(|x| *x = 0.0); self.hist.clear(); }
    pub fn step(&mut self, sym: usize) -> Vec<f64> { self.step_state(sym); self.feature(sym) }
    /// Advance reservoir state only (no feature allocation).
    pub fn step_state(&mut self, sym: usize) {
        // Scratch buffers, no per-character allocation (daily diet
        // streaming is millions of characters).
        std::mem::swap(&mut self.zr, &mut self.pr);
        std::mem::swap(&mut self.zi, &mut self.pi);
        let (pr, pi) = (&self.pr, &self.pi);
        let mut pair_pat = None; let mut tri_pat = None;
        if self.cfg.pair_tri {
            if let Some(&p1) = self.hist.last() {
                if self.cfg.phase_tokens {
                    // Phase-sum tokens (2026-12-29 daily merge): a pair /
                    // trigram pattern is the elementwise phasor product
                    // of its symbols' codebook patterns — token phase =
                    // sum of symbol phases. No hash, no trig, no cache,
                    // computed on the fly in the oscillator loop below;
                    // identical maths in the JS webpage port.
                } else {
                    let tok = p1 * 70 + sym + 1000;
                    if self.tok_cache.len() > 30_000 { self.tok_cache.clear(); }
                    pair_pat = Some(self.tok_cache.entry(tok).or_insert_with(|| std::rc::Rc::new(token_pattern(tok, self.cfg.n))).clone());
                    if self.hist.len() >= 2 {
                        let tok = (self.hist[self.hist.len()-2] * 70 + p1) * 70 + sym + 5000;
                        tri_pat = Some(self.tok_cache.entry(tok).or_insert_with(|| std::rc::Rc::new(token_pattern(tok, self.cfg.n))).clone());
                    }
                }
            }
        }
        let (gc, gs) = (0.73736887808f64, 0.67549029426f64); // golden angle
        for i in 0..self.cfg.n {
            let prev = if i == 0 { self.cfg.n - 1 } else { i - 1 };
            let rr = self.decay[i] * (self.cos_t[i] * pr[i] - self.sin_t[i] * pi[i]);
            let ri = self.decay[i] * (self.sin_t[i] * pr[i] + self.cos_t[i] * pi[i]);
            let mut cr = self.cfg.coupling * (gc * pr[prev] - gs * pi[prev]);
            let mut ci = self.cfg.coupling * (gs * pr[prev] + gc * pi[prev]);
            if self.cfg.quantum & QMULTI != 0 {
                // Multi-hop: couple across timescale bands (n/8, n/4
                // back on the ring), golden-angle rotation, half
                // strength each so total coupling energy is comparable.
                for off in [self.cfg.n / 8, self.cfg.n / 4] {
                    let j = (i + self.cfg.n - off.max(1)) % self.cfg.n;
                    cr += 0.5 * self.cfg.coupling * (gc * pr[j] - gs * pi[j]);
                    ci += 0.5 * self.cfg.coupling * (gs * pr[j] + gc * pi[j]);
                }
            }
            let mut zr = rr + cr + self.cfg.alpha * self.code_r[sym][i];
            let mut zi = ri + ci + self.cfg.alpha * self.code_i[sym][i];
            if let Some(pat) = &pair_pat { let (r, im) = &**pat; zr += self.cfg.alpha * 0.7 * r[i]; zi += self.cfg.alpha * 0.7 * im[i]; }
            if let Some(pat) = &tri_pat { let (r, im) = &**pat; zr += self.cfg.alpha * 0.5 * r[i]; zi += self.cfg.alpha * 0.5 * im[i]; }
            if self.cfg.pair_tri && self.cfg.phase_tokens {
                if let Some(&p1) = self.hist.last() {
                    let qr = self.code_r[p1][i] * self.code_r[sym][i]
                           - self.code_i[p1][i] * self.code_i[sym][i];
                    let qi = self.code_r[p1][i] * self.code_i[sym][i]
                           + self.code_i[p1][i] * self.code_r[sym][i];
                    zr += self.cfg.alpha * 0.7 * qr;
                    zi += self.cfg.alpha * 0.7 * qi;
                    if self.hist.len() >= 2 {
                        let p2 = self.hist[self.hist.len() - 2];
                        zr += self.cfg.alpha * 0.5
                            * (qr * self.code_r[p2][i] - qi * self.code_i[p2][i]);
                        zi += self.cfg.alpha * 0.5
                            * (qr * self.code_i[p2][i] + qi * self.code_r[p2][i]);
                    }
                }
            }
            let s = 1.0 / (1.0 + (zr * zr + zi * zi) / 4.0).sqrt();
            zr *= s; zi *= s;
            self.zr[i] = zr; self.zi[i] = zi;
        }
        if self.cfg.quantum & QENT != 0 {
            // AERA Quantum controlled-phase (CZ/CNOT-style) entangling
            // coupling: paired oscillators (i, i+n/2) rotate each
            // other's phase by 0.5 * Re(partner unit phasor) radians.
            // Classical simulation of the gate idea; no quantum claim.
            let half = self.cfg.n / 2;
            let (zr0, zi0) = (self.zr.clone(), self.zi.clone());
            for i in 0..half {
                let j = i + half;
                for (a, b) in [(i, j), (j, i)] {
                    let m = (zr0[b] * zr0[b] + zi0[b] * zi0[b]).sqrt().max(1e-9);
                    let (s, c) = (0.5 * zr0[b] / m).sin_cos();
                    self.zr[a] = c * zr0[a] - s * zi0[a];
                    self.zi[a] = s * zr0[a] + c * zi0[a];
                }
            }
        }
        self.hist.push(sym); if self.hist.len() > 2 { self.hist.remove(0); }
    }
    pub fn feature(&self, sym: usize) -> Vec<f64> {
        let mut f = Vec::with_capacity(self.cfg.dim());
        f.extend_from_slice(&self.zr); f.extend_from_slice(&self.zi);
        if self.cfg.augment { // current symbol's own phasor pattern, direct to readout
            f.extend_from_slice(&self.code_r[sym]); f.extend_from_slice(&self.code_i[sym]);
        }
        if self.cfg.square { // z^2: phase-doubled features, Re/Im
            for i in 0..self.cfg.n { f.push(self.zr[i]*self.zr[i] - self.zi[i]*self.zi[i]); }
            for i in 0..self.cfg.n { f.push(2.0 * self.zr[i] * self.zi[i]); }
        }
        // AERA Quantum features (paired oscillators i, i+n/2).
        let half = self.cfg.n / 2;
        if self.cfg.quantum & QPAIR != 0 {
            // Tensor-product terms: z_i*z_j (phase sum) Re/Im, then
            // z_i*conj(z_j) (phase difference) Re/Im.
            for i in 0..half { let j = i + half;
                f.push(self.zr[i]*self.zr[j] - self.zi[i]*self.zi[j]); }
            for i in 0..half { let j = i + half;
                f.push(self.zr[i]*self.zi[j] + self.zi[i]*self.zr[j]); }
            for i in 0..half { let j = i + half;
                f.push(self.zr[i]*self.zr[j] + self.zi[i]*self.zi[j]); }
            for i in 0..half { let j = i + half;
                f.push(self.zi[i]*self.zr[j] - self.zr[i]*self.zi[j]); }
        }
        if self.cfg.quantum & QPAIR2 != 0 {
            // Multi-offset qpair: rotated pairs (i, i+n/4 mod n).
            let off = self.cfg.n / 4;
            let pair = |i: usize| (i, (i + off) % self.cfg.n);
            for i in 0..half { let (a, j) = pair(i);
                f.push(self.zr[a]*self.zr[j] - self.zi[a]*self.zi[j]); }
            for i in 0..half { let (a, j) = pair(i);
                f.push(self.zr[a]*self.zi[j] + self.zi[a]*self.zr[j]); }
            for i in 0..half { let (a, j) = pair(i);
                f.push(self.zr[a]*self.zr[j] + self.zi[a]*self.zi[j]); }
            for i in 0..half { let (a, j) = pair(i);
                f.push(self.zi[a]*self.zr[j] - self.zr[a]*self.zi[j]); }
        }
        if self.cfg.quantum & QBORN != 0 {
            // Born-rule probabilities |z_i|^2.
            for i in 0..self.cfg.n { f.push(self.zr[i]*self.zr[i] + self.zi[i]*self.zi[i]); }
        }
        if self.cfg.quantum & QHAD != 0 {
            // Hadamard interference: (z_i+z_j)/sqrt2, (z_i-z_j)/sqrt2.
            let inv = std::f64::consts::FRAC_1_SQRT_2;
            for i in 0..half { let j = i + half; f.push((self.zr[i] + self.zr[j]) * inv); }
            for i in 0..half { let j = i + half; f.push((self.zi[i] + self.zi[j]) * inv); }
            for i in 0..half { let j = i + half; f.push((self.zr[i] - self.zr[j]) * inv); }
            for i in 0..half { let j = i + half; f.push((self.zi[i] - self.zi[j]) * inv); }
        }
        if self.cfg.quantum & QPROJ != 0 {
            // Project z -> y (64 complex dims), all-pairs products.
            let scale = (6.0 / self.cfg.n as f64).sqrt();
            let mut yr = [0.0f64; PROJ_P]; let mut yi = [0.0f64; PROJ_P];
            for p in 0..PROJ_P {
                let (mut ar, mut ai) = (0.0, 0.0);
                for i in 0..self.cfg.n {
                    let pr = (hash_uniform(0x9E3779B9, p, i) - 0.5) * scale;
                    let pi = (hash_uniform(0x85EBCA6B, p, i) - 0.5) * scale;
                    ar += pr * self.zr[i] - pi * self.zi[i];
                    ai += pr * self.zi[i] + pi * self.zr[i];
                }
                yr[p] = ar; yi[p] = ai;
            }
            for a in 0..PROJ_P { for b in a+1..PROJ_P {
                f.push(yr[a]*yr[b] - yi[a]*yi[b]); } }
            for a in 0..PROJ_P { for b in a+1..PROJ_P {
                f.push(yr[a]*yi[b] + yi[a]*yr[b]); } }
            for p in 0..PROJ_P { f.push(yr[p]*yr[p] - yi[p]*yi[p]); }
            for p in 0..PROJ_P { f.push(2.0 * yr[p] * yi[p]); }
            for p in 0..PROJ_P { f.push(yr[p]*yr[p] + yi[p]*yi[p]); }
        }
        for (flag, ord) in [(QTRI, 3usize), (QQUAD, 4), (QQUINT, 5)] {
            if self.cfg.quantum & flag != 0 {
                // Sampled raw multi-body phase products + variant with
                // last member conjugated (sum/difference phases).
                let mut prod_r = vec![0.0; TUPLE_M]; let mut prod_i = vec![0.0; TUPLE_M];
                let mut conj_r = vec![0.0; TUPLE_M]; let mut conj_i = vec![0.0; TUPLE_M];
                for t in 0..TUPLE_M {
                    let (mut ar, mut ai) = (1.0f64, 0.0f64);
                    let (mut br, mut bi) = (1.0f64, 0.0f64);
                    for k in 0..ord {
                        let i = tuple_index(t, k, ord, self.cfg.n);
                        let (zr, zi) = (self.zr[i], self.zi[i]);
                        let nr = ar * zr - ai * zi; ai = ar * zi + ai * zr; ar = nr;
                        let zi2 = if k == ord - 1 { -zi } else { zi };
                        let nr = br * zr - bi * zi2; bi = br * zi2 + bi * zr; br = nr;
                    }
                    prod_r[t] = ar; prod_i[t] = ai; conj_r[t] = br; conj_i[t] = bi;
                }
                f.extend(prod_r); f.extend(prod_i); f.extend(conj_r); f.extend(conj_i);
            }
        }
        f.push(1.0);
        f
    }
    /// Phases -> symbol: nearest codebook pattern to a phasor pattern,
    /// by correlation Re sum conj(codebook) * pattern.
    pub fn decode_pattern(&self, pr: &[f64], pi: &[f64]) -> usize {
        let mut best = (0usize, f64::MIN);
        for s in 0..n_sym() {
            let mut acc = 0.0;
            for i in 0..self.cfg.n { acc += self.code_r[s][i] * pr[i] + self.code_i[s][i] * pi[i]; }
            if acc > best.1 { best = (s, acc); }
        }
        best.0
    }
    /// Predicted phasor pattern from readout scores (clipped, normalised).
    pub fn pattern_from_scores(&self, scores: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let w: Vec<f64> = scores.iter().map(|s| s.max(0.0)).collect();
        let tot: f64 = w.iter().sum::<f64>().max(1e-12);
        let (mut pr, mut pi) = (vec![0.0; self.cfg.n], vec![0.0; self.cfg.n]);
        for s in 0..n_sym() {
            if w[s] <= 0.0 { continue; }
            let k = w[s] / tot;
            for i in 0..self.cfg.n { pr[i] += k * self.code_r[s][i]; pi[i] += k * self.code_i[s][i]; }
        }
        (pr, pi)
    }
}

/// Ridge multi-output readout via normal equations + Cholesky.
pub struct Readout { pub w: Vec<Vec<f64>> } // [feature][sym]
impl Readout {
    pub fn fit(xtx: &[Vec<f64>], xty: &[Vec<f64>], lambda: f64) -> Self {
        let d = xtx.len(); let a = xty[0].len();
        let mut l = vec![vec![0.0; d]; d];
        for i in 0..d {
            for j in 0..=i {
                let mut s = xtx[i][j] + if i == j { lambda } else { 0.0 };
                for k in 0..j { s -= l[i][k] * l[j][k]; }
                l[i][j] = if i == j { s.max(1e-12).sqrt() } else { s / l[j][j] };
            }
        }
        // solve L Y = XtY, then L^T W = Y
        let mut y = vec![vec![0.0; a]; d];
        for i in 0..d { for s in 0..a {
            let mut v = xty[i][s];
            for k in 0..i { v -= l[i][k] * y[k][s]; }
            y[i][s] = v / l[i][i];
        } }
        let mut w = vec![vec![0.0; a]; d];
        for i in (0..d).rev() { for s in 0..a {
            let mut v = y[i][s];
            for k in i + 1..d { v -= l[k][i] * w[k][s]; }
            w[i][s] = v / l[i][i];
        } }
        Readout { w }
    }
    pub fn scores(&self, f: &[f64]) -> Vec<f64> {
        let a = self.w[0].len();
        let mut out = vec![0.0; a];
        for (i, &fv) in f.iter().enumerate() {
            if fv != 0.0 { for s in 0..a { out[s] += fv * self.w[i][s]; } }
        }
        out
    }
}


pub struct Collected {
    pub xtx: Vec<Vec<f64>>, pub xty: Vec<Vec<f64>>,
    pub val_f: Vec<f32>, pub val_t: Vec<usize>,
    pub test_f: Vec<f32>, pub test_t: Vec<usize>, pub dim: usize,
    pub train_rows: usize,
}

/// Accumulate a block of train features into XtX/XtY (upper triangle),
/// row-parallel with scoped threads. Features are f32; sums f64.
fn accumulate(xtx: &mut [Vec<f64>], xty: &mut [Vec<f64>], block: &[f32], targets: &[usize], d: usize) {
    let rows = targets.len(); if rows == 0 { return; }
    for (r, &t) in targets.iter().enumerate() {
        for i in 0..d { xty[i][t] += block[r * d + i] as f64; }
    }
    // Transpose block so dot products are contiguous (vectorisable).
    let mut bt = vec![0f32; d * rows];
    for r in 0..rows { for i in 0..d { bt[i * rows + r] = block[r * d + i]; } }
    let nthreads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1).min(4);
    let chunk = (d + nthreads - 1) / nthreads;
    std::thread::scope(|sc| {
        for (ci, rows_xtx) in xtx.chunks_mut(chunk).enumerate() {
            let bt = &bt;
            sc.spawn(move || {
                let i0 = ci * chunk;
                for (li, row) in rows_xtx.iter_mut().enumerate() {
                    let i = i0 + li;
                    let bi = &bt[i * rows..(i + 1) * rows];
                    for j in i..d {
                        let bj = &bt[j * rows..(j + 1) * rows];
                        let mut acc = 0f32;
                        for r in 0..rows { acc += bi[r] * bj[r]; }
                        row[j] += acc as f64;
                    }
                }
            });
        }
    });
}

/// Stream corpus once: accumulate train normal equations in blocks,
/// store val/test features flat f32. Splits contiguous; state flows.
pub fn collect(cfg: Cfg, ids: &[usize], train_end: usize, val_end: usize) -> Collected {
    let d = cfg.dim(); let a = n_sym();
    let mut xtx = vec![vec![0.0; d]; d];
    let mut xty = vec![vec![0.0; a]; d];
    let (mut val_f, mut val_t, mut test_f, mut test_t) = (vec![], vec![], vec![], vec![]);
    let mut br = Bridge::new(cfg);
    let (mut block, mut block_t) = (Vec::<f32>::new(), Vec::<usize>::new());
    for t in 0..ids.len() - 1 {
        let f = br.step(ids[t]);
        let target = ids[t + 1];
        if t < 200 { continue; }
        if t < train_end {
            block.extend(f.iter().map(|v| *v as f32)); block_t.push(target);
            if block_t.len() >= 1024 { accumulate(&mut xtx, &mut xty, &block, &block_t, d); block.clear(); block_t.clear(); }
        } else if t < val_end { val_f.extend(f.iter().map(|v| *v as f32)); val_t.push(target); }
        else { test_f.extend(f.iter().map(|v| *v as f32)); test_t.push(target); }
    }
    if !block_t.is_empty() { accumulate(&mut xtx, &mut xty, &block, &block_t, d); }
    for i in 0..d { for j in 0..i { xtx[i][j] = xtx[j][i]; } }
    Collected { xtx, xty, val_f, val_t, test_f, test_t, dim: d, train_rows: 0 }
}

/// collect() with train-row stride (screening: same split/val/test,
/// fewer train rows accumulated; context still streams every char).
pub fn collect_stride(cfg: Cfg, ids: &[usize], train_end: usize, val_end: usize, stride: usize) -> Collected {
    let d = cfg.dim(); let a = n_sym();
    let mut xtx = vec![vec![0.0; d]; d];
    let mut xty = vec![vec![0.0; a]; d];
    let (mut val_f, mut val_t, mut test_f, mut test_t) = (vec![], vec![], vec![], vec![]);
    let mut br = Bridge::new(cfg);
    let (mut block, mut block_t) = (Vec::<f32>::new(), Vec::<usize>::new());
    for t in 0..ids.len() - 1 {
        br.step_state(ids[t]);
        if t < 200 { continue; }
        if t < train_end {
            if t % stride != 0 { continue; }
            let f = br.feature(ids[t]);
            block.extend(f.iter().map(|v| *v as f32)); block_t.push(ids[t + 1]);
            if block_t.len() >= 1024 { accumulate(&mut xtx, &mut xty, &block, &block_t, d); block.clear(); block_t.clear(); }
        } else if t < val_end {
            let f = br.feature(ids[t]);
            val_f.extend(f.iter().map(|v| *v as f32)); val_t.push(ids[t + 1]);
        } else {
            let f = br.feature(ids[t]);
            test_f.extend(f.iter().map(|v| *v as f32)); test_t.push(ids[t + 1]);
        }
    }
    if !block_t.is_empty() { accumulate(&mut xtx, &mut xty, &block, &block_t, d); }
    for i in 0..d { for j in 0..i { xtx[i][j] = xtx[j][i]; } }
    Collected { xtx, xty, val_f, val_t, test_f, test_t, dim: d, train_rows: 0 }
}

/// Add extra training-only corpus (Americo's own book text) into the
/// normal equations. Never touches val/test.
pub fn collect_extra(cfg: Cfg, ids: &[usize], cap: usize, col: &mut Collected) { collect_extra_stride(cfg, ids, cap, 1, col) }
/// Strided variant: stream every character (context), accumulate
/// readout equations every `stride`-th step (big corpora, bounded cost).
pub fn collect_extra_stride(cfg: Cfg, ids: &[usize], cap: usize, stride: usize, col: &mut Collected) {
    let d = cfg.dim();
    let mut br = Bridge::new(cfg);
    let (mut block, mut block_t) = (Vec::<f32>::new(), Vec::<usize>::new());
    for t in 0..ids.len().saturating_sub(1).min(cap) {
        br.step_state(ids[t]);
        if t < 200 || t % stride != 0 { continue; }
        let f = br.feature(ids[t]);
        block.extend(f.iter().map(|v| *v as f32)); block_t.push(ids[t + 1]);
        if block_t.len() >= 1024 { accumulate(&mut col.xtx, &mut col.xty, &block, &block_t, d); block.clear(); block_t.clear(); }
    }
    if !block_t.is_empty() { accumulate(&mut col.xtx, &mut col.xty, &block, &block_t, d); }
    for i in 0..d { for j in 0..i { col.xtx[i][j] = col.xtx[j][i]; } }
}


/// Dual-ridge row dump (2026-12-30): stream one corpus exactly as
/// collect_extra_stride does (same warm-up, stride and feature
/// alignment: feature after stepping ids[t], target ids[t+1]) but
/// write the feature rows themselves -- row-major little-endian f32
/// plus one u8 target per row -- instead of accumulating XtX.
/// At production size (n=640, quantum=915, dim=19041) the primal
/// normal equations are a 19041x19041 f64 matrix whose scalar
/// Cholesky is infeasible here; the dual form
/// alpha=(X X^T+lambda I)^-1 Y, W=X^T alpha needs only the rows
/// (dual_ridge.py solves it with BLAS). `eligible` is a running
/// counter of stride-eligible rows across the whole manifest;
/// keep_frac<1 keeps an evenly spaced deterministic subset of the
/// eligible rows (floor((i+1)*k)>floor(i*k)), preserving each
/// source's share of the diet while bounding the dual size.
/// Returns (eligible rows seen here, rows written).
pub fn dump_rows_stride(cfg: Cfg, ids: &[usize], cap: usize, stride: usize,
                        keep_frac: f64, eligible: &mut u64,
                        feat_out: &mut dyn std::io::Write,
                        target_out: &mut dyn std::io::Write) -> (usize, usize) {
    let mut br = Bridge::new(cfg);
    let (mut elig_here, mut rows) = (0usize, 0usize);
    let mut buf: Vec<u8> = Vec::with_capacity(1 << 20);
    let mut tbuf: Vec<u8> = Vec::new();
    for t in 0..ids.len().saturating_sub(1).min(cap) {
        br.step_state(ids[t]);
        if t < 200 || t % stride.max(1) != 0 { continue; }
        let idx = *eligible;
        *eligible += 1;
        elig_here += 1;
        if keep_frac < 1.0
            && ((idx as f64) * keep_frac).floor()
                == (((idx + 1) as f64) * keep_frac).floor() { continue; }
        let f = br.feature(ids[t]);
        for v in &f { buf.extend_from_slice(&(*v as f32).to_le_bytes()); }
        tbuf.push(ids[t + 1] as u8);
        rows += 1;
        if buf.len() >= (1 << 20) {
            feat_out.write_all(&buf).unwrap(); buf.clear();
            target_out.write_all(&tbuf).unwrap(); tbuf.clear();
        }
    }
    if !buf.is_empty() { feat_out.write_all(&buf).unwrap(); }
    if !tbuf.is_empty() { target_out.write_all(&tbuf).unwrap(); }
    (elig_here, rows)
}

pub fn accuracy(ro: &Readout, feats: &[f32], dim: usize, targets: &[usize]) -> (f64, f64) {
    let (mut top1, mut top5) = (0usize, 0usize);
    for (r, &t) in targets.iter().enumerate() {
        let f: Vec<f64> = feats[r * dim..(r + 1) * dim].iter().map(|v| *v as f64).collect();
        let s = ro.scores(&f);
        let mut idx: Vec<usize> = (0..s.len()).collect();
        idx.sort_by(|&x, &y| s[y].partial_cmp(&s[x]).unwrap());
        if idx[0] == t { top1 += 1; }
        if idx[..5].contains(&t) { top5 += 1; }
    }
    (top1 as f64 / targets.len() as f64, top5 as f64 / targets.len() as f64)
}

/// Stream a held-out text through a trained readout; accuracy.
pub fn eval_stream(cfg: Cfg, ro: &Readout, ids: &[usize]) -> (f64, f64) {
    let mut br = Bridge::new(cfg);
    let (mut top1, mut top5, mut tot) = (0usize, 0usize, 0usize);
    for t in 0..ids.len() - 1 {
        let f = br.step(ids[t]);
        if t < 200 { continue; }
        let s = ro.scores(&f);
        let mut idx: Vec<usize> = (0..s.len()).collect();
        idx.sort_by(|&x, &y| s[y].partial_cmp(&s[x]).unwrap());
        if idx[0] == ids[t + 1] { top1 += 1; }
        if idx[..5].contains(&ids[t + 1]) { top5 += 1; }
        tot += 1;
    }
    (top1 as f64 / tot as f64, top5 as f64 / tot as f64)
}

/// Held-out stream accuracy scoring every `stride`-th character
/// (context still streams every character). For daily merge reports.
pub fn eval_stream_stride(cfg: Cfg, ro: &Readout, ids: &[usize], stride: usize) -> (f64, f64, usize) {
    let mut br = Bridge::new(cfg);
    let (mut top1, mut top5, mut tot) = (0usize, 0usize, 0usize);
    for t in 0..ids.len().saturating_sub(1) {
        let f = br.step(ids[t]);
        if t < 200 || t % stride != 0 { continue; }
        let s = ro.scores(&f);
        let mut idx: Vec<usize> = (0..s.len()).collect();
        idx.sort_by(|&x, &y| s[y].partial_cmp(&s[x]).unwrap());
        if idx[0] == ids[t + 1] { top1 += 1; }
        if idx[..5].contains(&ids[t + 1]) { top5 += 1; }
        tot += 1;
    }
    (top1 as f64 / tot.max(1) as f64, top5 as f64 / tot.max(1) as f64, tot)
}

/// N-gram baseline (argmax, backoff), same split.
pub fn ngram_accuracy(ids: &[usize], order: usize, train_end: usize, test_start: usize) -> f64 {
    let a = n_sym();
    let mut counts: Vec<HashMap<Vec<usize>, Vec<u32>>> = (0..=order).map(|_| HashMap::new()).collect();
    for t in order..train_end {
        for o in 0..=order {
            let ctx: Vec<usize> = ids[t - o..t].to_vec();
            counts[o].entry(ctx).or_insert_with(|| vec![0; a])[ids[t]] += 1;
        }
    }
    let (mut hit, mut tot) = (0usize, 0usize);
    for t in test_start..ids.len() {
        let mut pred = 0usize;
        for o in (0..=order).rev() {
            if t < o { continue; }
            let ctx: Vec<usize> = ids[t - o..t].to_vec();
            if let Some(c) = counts[o].get(&ctx) {
                if c.iter().sum::<u32>() >= 2 || o == 0 {
                    pred = (0..a).max_by_key(|&s| c[s]).unwrap();
                    break;
                }
            }
        }
        if pred == ids[t] { hit += 1; }
        tot += 1;
    }
    hit as f64 / tot as f64
}

fn b64(data: &[u8]) -> String {
    const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for ch in data.chunks(3) {
        let b = [ch[0], *ch.get(1).unwrap_or(&0), *ch.get(2).unwrap_or(&0)];
        out.push(T[(b[0] >> 2) as usize] as char);
        out.push(T[(((b[0] & 3) << 4) | (b[1] >> 4)) as usize] as char);
        out.push(if ch.len() > 1 { T[(((b[1] & 15) << 2) | (b[2] >> 6)) as usize] as char } else { '=' });
        out.push(if ch.len() > 2 { T[(b[2] & 63) as usize] as char } else { '=' });
    }
    out
}

// ---- Semantic cloze evaluation (2026-12-29, Grok: "semantics is
// the next test") ----
// Next-char accuracy measures rhythm; this measures whether the
// phase state knows WHICH word belongs. Held-out books only
// (corpus/heldout/*, never in any diet): take a content word in
// context, offer the true word plus 3 distractors matched on length
// (+-1) and training-corpus frequency (log-freq within 0.6, one
// suffix-matched where possible), score each candidate word
// char-by-char as total log-softmax (T=0.2) of readout scores,
// including the trailing space. Chance = 25%. Baselines: word
// frequency alone, and a char n-gram (context 4, backoff) trained
// on the same literature-train text. Validation book (tale) picks
// the configuration; test books (northanger, oliver) confirm.
pub struct Cloze { pub context: Vec<usize>, pub word: String, pub cands: Vec<String> }
const STOP: &[&str] = &["that","with","from","this","have","were","been","will","would","there","their","which","when","what","your","than","then","them","into","upon","over","such","only","also","more","most","some","very","much","many","well","just","like","make","made","time","know","take","come","came","said","says","look","went","back","down","even","still","being","about","after","before","under","again","where","while","through","should","could","other","those","these","himself","herself","itself","myself","yourself","little","great","first","every","never","always","often","once","twice","here","there","away","upon","onto","among","against","without","within","towards","toward","across","behind","beyond","except","however","therefore","indeed","perhaps","almost","quite","rather","enough","together","him","her","his","she","they","them","you","your","our","their","its","was","are","had","has","not","but","all","any","can","one","two","out","who","how","now","old","new","day","man","men","way","thing","things"];
fn word_freq(text: &str) -> HashMap<String, u32> {
    let mut m: HashMap<String, u32> = HashMap::new();
    let mut cur = String::new();
    for c in text.chars().chain(std::iter::once(' ')) {
        if c.is_ascii_alphabetic() { cur.push(c.to_ascii_lowercase()); }
        else { if (4..=10).contains(&cur.len()) { *m.entry(cur.clone()).or_insert(0) += 1; } cur.clear(); }
    }
    m
}
fn hash_str(s: &str) -> u64 { let mut h = 0xcbf29ce484222325u64; for b in s.bytes() { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); } h }
pub fn build_cloze(book: &str, text: &str, freq: &HashMap<String, u32>, target_n: usize) -> Vec<Cloze> {
    let lower: Vec<char> = text.chars().map(|c| c.to_ascii_lowercase()).collect();
    let mut pool: Vec<(&String, u32)> = freq.iter().filter(|(_, &f)| f >= 30).map(|(w, &f)| (w, f)).collect();
    pool.sort();
    // eligible word positions
    let mut spots: Vec<(usize, String)> = Vec::new();
    let mut i = 0usize;
    while i < lower.len() {
        if lower[i].is_ascii_alphabetic() {
            let s = i; while i < lower.len() && lower[i].is_ascii_alphabetic() { i += 1; }
            let w: String = lower[s..i].iter().collect();
            if (4..=10).contains(&w.len()) && s > 200 && lower[s - 1] == ' '
                && !STOP.contains(&w.as_str()) && freq.get(&w).copied().unwrap_or(0) >= 30 {
                spots.push((s, w));
            }
        } else { i += 1; }
    }
    if spots.is_empty() { return vec![]; }
    let stride = (spots.len() / target_n.max(1)).max(1);
    let mut items = Vec::new();
    for (k, (s, w)) in spots.iter().step_by(stride).enumerate() {
        if items.len() >= target_n { break; }
        let ctx: String = lower[s.saturating_sub(200)..*s].iter().collect();
        let lf = (freq[w] as f64).ln();
        let mut elig: Vec<&String> = pool.iter()
            .filter(|(c, f)| *c != w && c.len().abs_diff(w.len()) <= 1
                && (( *f as f64).ln() - lf).abs() <= 0.6 && !ctx.contains(c.as_str()))
            .map(|(c, _)| *c).collect();
        elig.sort_by_key(|c| hash_str(&format!("{}:{}:{}:{}", book, k, w, c)));
        let mut cands = vec![w.clone()];
        // one suffix-matched (same last two letters) if available
        if let Some(c) = elig.iter().find(|c| c.ends_with(&w[w.len()-2..])) { cands.push((*c).clone()); }
        for c in &elig { if cands.len() >= 4 { break; } if !cands.contains(c) { cands.push((*c).clone()); } }
        if cands.len() == 4 {
            items.push(Cloze { context: ctx.chars().map(sym_id).collect(), word: w.clone(), cands });
        }
    }
    items
}
fn log_softmax(scores: &[f64], temp: f64, sym: usize) -> f64 {
    let mx = scores.iter().cloned().fold(f64::MIN, f64::max);
    let z: f64 = scores.iter().map(|s| ((s - mx) / temp).exp()).sum();
    (scores[sym] - mx) / temp - z.ln()
}
pub fn cloze_accuracy(cfg: Cfg, ro: &Readout, items: &[Cloze]) -> Vec<(String, f64)> {
    // Per candidate, per character: full readout score vector.
    // Report several scorings of the SAME predictions so temperature
    // calibration is measured, not assumed. Primary (predeclared):
    // total log-softmax T=0.2 including trailing space.
    let mut all: Vec<Vec<Vec<(Vec<f64>, usize)>>> = Vec::new();
    for it in items {
        let mut br = Bridge::new(cfg);
        let mut f = vec![];
        for &s in &it.context { f = br.step(s); }
        let (zr0, zi0, hist0, f0) = (br.zr.clone(), br.zi.clone(), br.hist.clone(), f);
        let mut item_scores = Vec::new();
        for cand in &it.cands {
            br.zr = zr0.clone(); br.zi = zi0.clone(); br.hist = hist0.clone();
            let mut ff = f0.clone(); let mut chars = Vec::new();
            for c in cand.chars().chain(std::iter::once(' ')) {
                chars.push((ro.scores(&ff), sym_id(c)));
                ff = br.step(sym_id(c));
            }
            item_scores.push(chars);
        }
        all.push(item_scores);
    }
    let mut out: Vec<(String, f64)> = Vec::new();
    let mut eval = |name: &str, score: &dyn Fn(&Vec<(Vec<f64>, usize)>) -> f64| {
        let hit = all.iter().filter(|item| {
            item.iter().enumerate().max_by(|a, b| score(a.1).partial_cmp(&score(b.1)).unwrap()).map(|(i, _)| i) == Some(0)
        }).count();
        out.push((name.to_string(), hit as f64 / all.len().max(1) as f64));
    };
    for t in [0.1f64, 0.2, 0.5, 1.0, 2.0] {
        eval(&format!("total_T{}", t), &|chars| chars.iter().map(|(s, y)| log_softmax(s, t, *y)).sum());
        eval(&format!("mean_T{}", t), &|chars| chars.iter().map(|(s, y)| log_softmax(s, t, *y)).sum::<f64>() / chars.len() as f64);
    }
    eval("raw_total", &|chars| chars.iter().map(|(s, y)| s[*y]).sum());
    eval("raw_mean", &|chars| chars.iter().map(|(s, y)| s[*y]).sum::<f64>() / chars.len() as f64);
    eval("first_letter_T0.5", &|chars| log_softmax(&chars[0].0, 0.5, chars[0].1));
    eval("first2_T0.5", &|chars| chars[..2.min(chars.len())].iter().map(|(s, y)| log_softmax(s, 0.5, *y)).sum());
    eval("no_trailing_T0.5", &|chars| chars[..chars.len()-1].iter().map(|(s, y)| log_softmax(s, 0.5, *y)).sum());
    out
}
// Multi-horizon readout (semantic improvement candidate): same
// phase features, readout also trained to predict the character
// +2..+8 ahead. Sequential cloze scoring washes out: once a
// distractor's first letters are fed in, the model happily spells
// any real word. The horizon readout asks the pre-word phase state
// directly which word is coming -- semantics, not spelling.
fn accumulate_multi(xtx: &mut [Vec<f64>], xty: &mut [Vec<f64>], block: &[f32], targets: &[Vec<usize>], weights: &[f64], d: usize) {
    // targets[h][r] = symbol at horizon h+1 for row r
    let rows = targets[0].len(); if rows == 0 { return; }
    for (h, tg) in targets.iter().enumerate() {
        for (r, &t) in tg.iter().enumerate() {
            for i in 0..d { xty[i][h * n_sym() + t] += weights[r] * block[r * d + i] as f64; }
        }
    }
    let mut bt = vec![0f32; d * rows];
    for r in 0..rows { let sw = weights[r].sqrt() as f32; for i in 0..d { bt[i * rows + r] = sw * block[r * d + i]; } }
    let nthreads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1).min(4);
    let chunk = (d + nthreads - 1) / nthreads;
    std::thread::scope(|sc| {
        for (ci, rows_xtx) in xtx.chunks_mut(chunk).enumerate() {
            let bt = &bt;
            sc.spawn(move || {
                let i0 = ci * chunk;
                for (li, row) in rows_xtx.iter_mut().enumerate() {
                    let i = i0 + li;
                    let bi = &bt[i * rows..(i + 1) * rows];
                    for j in i..d {
                        let bj = &bt[j * rows..(j + 1) * rows];
                        let mut acc = 0f32;
                        for r in 0..rows { acc += bi[r] * bj[r]; }
                        row[j] += acc as f64;
                    }
                }
            });
        }
    });
}
pub fn collect_horizon(cfg: Cfg, ids: &[usize], stride: usize, horizons: usize, word_weight: f64) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let d = cfg.dim(); let a = n_sym();
    let mut xtx = vec![vec![0.0; d]; d];
    let mut xty = vec![vec![0.0; a * horizons]; d];
    let mut br = Bridge::new(cfg);
    let (mut block, mut targets, mut weights) = (Vec::<f32>::new(), vec![Vec::<usize>::new(); horizons], Vec::<f64>::new());
    for t in 0..ids.len().saturating_sub(horizons + 1) {
        br.step_state(ids[t]);
        if t < 200 || t % stride != 0 { continue; }
        let f = br.feature(ids[t]);
        block.extend(f.iter().map(|v| *v as f32));
        for h in 0..horizons { targets[h].push(ids[t + 1 + h]); }
        // Word-start rows (predicting a word's first letter) carry
        // the semantics; optional upweighting in normal equations.
        weights.push(if ids[t] == sym_id(' ') { word_weight } else { 1.0 });
        if targets[0].len() >= 1024 {
            accumulate_multi(&mut xtx, &mut xty, &block, &targets, &weights, d);
            block.clear(); weights.clear(); for tg in targets.iter_mut() { tg.clear(); }
        }
    }
    if !targets[0].is_empty() { accumulate_multi(&mut xtx, &mut xty, &block, &targets, &weights, d); }
    for i in 0..d { for j in 0..i { xtx[i][j] = xtx[j][i]; } }
    (xtx, xty)
}
pub fn cloze_horizon_accuracy(cfg: Cfg, ro: &Readout, horizons: usize, items: &[Cloze]) -> Vec<(String, f64)> {
    // ro columns: horizon h (1-based) slice [(h-1)*70, h*70)
    let a = n_sym();
    let slice = |scores: &[f64], h: usize| scores[(h - 1) * a..h * a].to_vec();
    let mut all: Vec<Vec<(Vec<(Vec<f64>, usize)>, Vec<(Vec<f64>, usize)>)>> = Vec::new();
    for it in items {
        let mut br = Bridge::new(cfg);
        let mut f = vec![];
        for &s in &it.context { f = br.step(s); }
        let (zr0, zi0, hist0, f0) = (br.zr.clone(), br.zi.clone(), br.hist.clone(), f);
        let pre = ro.scores(&f0);
        let mut item = Vec::new();
        for cand in &it.cands {
            // horizon scores from pre-word state only
            let mut hz = Vec::new();
            for (j, c) in cand.chars().chain(std::iter::once(' ')).enumerate() {
                let h = j + 1;
                if h <= horizons { hz.push((slice(&pre, h), sym_id(c))); }
            }
            // sequential scores with horizon-1 readout
            br.zr = zr0.clone(); br.zi = zi0.clone(); br.hist = hist0.clone();
            let mut ff = f0.clone(); let mut seq = Vec::new();
            for c in cand.chars().chain(std::iter::once(' ')) {
                seq.push((slice(&ro.scores(&ff), 1), sym_id(c)));
                ff = br.step(sym_id(c));
            }
            item.push((hz, seq));
        }
        all.push(item);
    }
    let mut out: Vec<(String, f64)> = Vec::new();
    let mut eval = |name: &str, score: &dyn Fn(&(Vec<(Vec<f64>, usize)>, Vec<(Vec<f64>, usize)>)) -> f64| {
        let hit = all.iter().filter(|item| {
            item.iter().enumerate().max_by(|x, y| score(x.1).partial_cmp(&score(y.1)).unwrap()).map(|(i, _)| i) == Some(0)
        }).count();
        out.push((name.to_string(), hit as f64 / all.len().max(1) as f64));
    };
    for t in [0.1f64, 0.2, 0.5, 1.0] {
        eval(&format!("horizon_total_T{}", t), &|(hz, _)| hz.iter().map(|(s, y)| log_softmax(s, t, *y)).sum());
        eval(&format!("horizon_mean_T{}", t), &|(hz, _)| hz.iter().map(|(s, y)| log_softmax(s, t, *y)).sum::<f64>() / hz.len() as f64);
    }
    eval("seq_total_T0.1", &|(_, seq)| seq.iter().map(|(s, y)| log_softmax(s, 0.1, *y)).sum());
    for w in [0.5f64, 1.0, 2.0] {
        eval(&format!("seq+horizon_x{}", w), &|(hz, seq)|
            seq.iter().map(|(s, y)| log_softmax(s, 0.1, *y)).sum::<f64>()
            + w * hz.iter().map(|(s, y)| log_softmax(s, 0.5, *y)).sum::<f64>());
    }
    out
}
// Char n-gram baseline, context 4 with backoff alpha=5, sparse counts.
pub struct Ngram { counts: HashMap<u64, HashMap<u8, u32>>, totals: HashMap<u64, u32> }
impl Ngram {
    pub fn train(ids: &[usize]) -> Self {
        let (mut counts, mut totals) = (HashMap::new(), HashMap::new());
        for t in 0..ids.len() {
            for o in 0..=4usize {
                if t < o { continue; }
                let mut key = 1u64; for s in &ids[t-o..t] { key = key * 70 + *s as u64; }
                *counts.entry(key).or_insert_with(HashMap::new).entry(ids[t] as u8).or_insert(0) += 1;
                *totals.entry(key).or_insert(0) += 1;
            }
        }
        Ngram { counts, totals }
    }
    fn prob(&self, ctx: &[usize], sym: usize) -> f64 {
        let o = ctx.len().min(4); let ctx = &ctx[ctx.len()-o..];
        let mut key = 1u64; for s in ctx { key = key * 70 + *s as u64; }
        let cnt = self.counts.get(&key).and_then(|m| m.get(&(sym as u8))).copied().unwrap_or(0) as f64;
        let tot = self.totals.get(&key).copied().unwrap_or(0) as f64;
        if o == 0 { return (cnt + 0.1) / (tot + 0.1 * n_sym() as f64); }
        (cnt + 5.0 * self.prob(&ctx[1..], sym)) / (tot + 5.0)
    }
    pub fn cloze_accuracy(&self, items: &[Cloze]) -> f64 {
        let mut hit = 0usize;
        for it in items {
            let mut best = (0usize, f64::MIN);
            for (ci, cand) in it.cands.iter().enumerate() {
                let mut ctx = it.context.clone(); let mut tot = 0.0;
                for c in cand.chars().chain(std::iter::once(' ')) {
                    tot += self.prob(&ctx, sym_id(c)).ln(); ctx.push(sym_id(c));
                }
                if tot > best.1 { best = (ci, tot); }
            }
            if best.0 == 0 { hit += 1; }
        }
        hit as f64 / items.len().max(1) as f64
    }
}


/// Dump horizon training + cloze + char-eval features for GPU ridge
/// solve (Kaggle, 2026-12-29 Grok scale advice): reservoir streaming
/// stays Rust/CPU, the superlinear normal-equation accumulation and
/// Cholesky move to GPU (PyTorch). Files: <prefix>-train.bin f32 LE
/// [rows,dim], -targets.bin u8 [rows,8], -weights.bin f32 [rows],
/// -cloze-<book>.bin f32 [items,dim] pre-word features + .txt
/// candidates, -char-<book>.bin/-targets.bin held-out stream sample.
pub fn dump_semantics(cfg: Cfg, lit_ids: &[usize], stride: usize, ww: f64,
                      items: &[(&str, Vec<Cloze>, Vec<usize>)], prefix: &str) {
    use std::io::Write;
    let d = cfg.dim();
    let mut br = Bridge::new(cfg);
    let mut tf = std::io::BufWriter::new(std::fs::File::create(format!("{}-train.bin", prefix)).unwrap());
    let mut tg = std::io::BufWriter::new(std::fs::File::create(format!("{}-targets.bin", prefix)).unwrap());
    let mut wt = std::io::BufWriter::new(std::fs::File::create(format!("{}-weights.bin", prefix)).unwrap());
    let mut rows = 0usize;
    for t in 0..lit_ids.len().saturating_sub(9) {
        br.step_state(lit_ids[t]);
        if t < 200 || t % stride != 0 { continue; }
        let f = br.feature(lit_ids[t]);
        for v in &f { tf.write_all(&(*v as f32).to_le_bytes()).unwrap(); }
        for h in 0..8 { tg.write_all(&[lit_ids[t + 1 + h] as u8]).unwrap(); }
        let w = if lit_ids[t] == sym_id(' ') { ww } else { 1.0 };
        wt.write_all(&(w as f32).to_le_bytes()).unwrap();
        rows += 1;
    }
    drop(tf); drop(tg); drop(wt);
    for (b, it, hids) in items {
        let mut cf = std::io::BufWriter::new(std::fs::File::create(format!("{}-cloze-{}.bin", prefix, b)).unwrap());
        let mut ct = String::new();
        for item in it {
            let mut br = Bridge::new(cfg);
            let mut f = vec![];
            for &sy in &item.context { f = br.step(sy); }
            for v in &f { cf.write_all(&(*v as f32).to_le_bytes()).unwrap(); }
            ct.push_str(&item.cands.join("\t")); ct.push('\n');
        }
        drop(cf);
        std::fs::write(format!("{}-cloze-{}.txt", prefix, b), ct).unwrap();
        // held-out char sample, stride 10 (same as eval_stream_stride)
        let mut br = Bridge::new(cfg);
        let mut xf = std::io::BufWriter::new(std::fs::File::create(format!("{}-char-{}.bin", prefix, b)).unwrap());
        let mut xt = std::io::BufWriter::new(std::fs::File::create(format!("{}-char-{}-targets.bin", prefix, b)).unwrap());
        for t in 0..hids.len().saturating_sub(1) {
            br.step_state(hids[t]);
            if t < 200 || t % 10 != 0 { continue; }
            let f = br.feature(hids[t]);
            for v in &f { xf.write_all(&(*v as f32).to_le_bytes()).unwrap(); }
            xt.write_all(&[hids[t + 1] as u8]).unwrap();
        }
    }
    std::fs::write(format!("{}-meta.txt", prefix),
        format!("dim={} rows={} n={} stride={} quantum={} coupling={} decay={} wordweight={}\n",
                d, rows, cfg.n, stride, cfg.quantum, cfg.coupling, cfg.decay_scale, ww)).unwrap();
    println!("DUMP {} dim={} rows={}", prefix, d, rows);
}

/// Dump raw reservoir state (zr, zi, current symbol) instead of
/// features, for readout-feature screens (2026-12-30, Grok readout
/// advice + Americo's combinations question): every candidate
/// feature set (extra offsets, random pairs/triples/quadruples,
/// random projection then all pairs) is then constructed in numpy
/// from IDENTICAL states, so arms differ only in how they measure
/// the phase state. Combinations are not tokens to enumerate: the
/// state/dynamics hold them implicitly; features are measurements.
/// Files mirror dump_semantics: <prefix>-train.bin f32 [rows,2n],
/// -sym.bin u8, -targets.bin u8 [rows,8], -weights.bin f32,
/// -cloze-<book>.bin/.txt, -char-<book>.bin/-sym.bin/-targets.bin.
pub fn dump_state(cfg: Cfg, lit_ids: &[usize], stride: usize, ww: f64,
                  items: &[(&str, Vec<Cloze>, Vec<usize>)], prefix: &str) {
    use std::io::Write;
    let mut br = Bridge::new(cfg);
    let mut tf = std::io::BufWriter::new(std::fs::File::create(format!("{}-train.bin", prefix)).unwrap());
    let mut sf = std::io::BufWriter::new(std::fs::File::create(format!("{}-sym.bin", prefix)).unwrap());
    let mut tg = std::io::BufWriter::new(std::fs::File::create(format!("{}-targets.bin", prefix)).unwrap());
    let mut wt = std::io::BufWriter::new(std::fs::File::create(format!("{}-weights.bin", prefix)).unwrap());
    let mut rows = 0usize;
    for t in 0..lit_ids.len().saturating_sub(9) {
        br.step_state(lit_ids[t]);
        if t < 200 || t % stride != 0 { continue; }
        for v in br.zr.iter().chain(br.zi.iter()) { tf.write_all(&(*v as f32).to_le_bytes()).unwrap(); }
        sf.write_all(&[lit_ids[t] as u8]).unwrap();
        for h in 0..8 { tg.write_all(&[lit_ids[t + 1 + h] as u8]).unwrap(); }
        let w = if lit_ids[t] == sym_id(' ') { ww } else { 1.0 };
        wt.write_all(&(w as f32).to_le_bytes()).unwrap();
        rows += 1;
    }
    drop(tf); drop(sf); drop(tg); drop(wt);
    for (b, it, hids) in items {
        let mut cf = std::io::BufWriter::new(std::fs::File::create(format!("{}-cloze-{}.bin", prefix, b)).unwrap());
        let mut cs = std::io::BufWriter::new(std::fs::File::create(format!("{}-cloze-{}-sym.bin", prefix, b)).unwrap());
        let mut ct = String::new();
        for item in it {
            let mut br = Bridge::new(cfg);
            for &sy in &item.context { br.step_state(sy); }
            for v in br.zr.iter().chain(br.zi.iter()) { cf.write_all(&(*v as f32).to_le_bytes()).unwrap(); }
            cs.write_all(&[*item.context.last().unwrap_or(&0) as u8]).unwrap();
            ct.push_str(&item.cands.join("\t")); ct.push('\n');
        }
        drop(cf); drop(cs);
        std::fs::write(format!("{}-cloze-{}.txt", prefix, b), ct).unwrap();
        let mut br = Bridge::new(cfg);
        let mut xf = std::io::BufWriter::new(std::fs::File::create(format!("{}-char-{}.bin", prefix, b)).unwrap());
        let mut xs = std::io::BufWriter::new(std::fs::File::create(format!("{}-char-{}-sym.bin", prefix, b)).unwrap());
        let mut xt = std::io::BufWriter::new(std::fs::File::create(format!("{}-char-{}-targets.bin", prefix, b)).unwrap());
        for t in 0..hids.len().saturating_sub(1) {
            br.step_state(hids[t]);
            if t < 200 || t % 10 != 0 { continue; }
            for v in br.zr.iter().chain(br.zi.iter()) { xf.write_all(&(*v as f32).to_le_bytes()).unwrap(); }
            xs.write_all(&[hids[t] as u8]).unwrap();
            xt.write_all(&[hids[t + 1] as u8]).unwrap();
        }
    }
    std::fs::write(format!("{}-meta.txt", prefix),
        format!("dim={} rows={} n={} stride={} quantum={} coupling={} decay={} wordweight={} state=1\n",
                cfg.dim(), rows, cfg.n, stride, cfg.quantum, cfg.coupling, cfg.decay_scale, ww)).unwrap();
    println!("DUMP-STATE {} n={} rows={}", prefix, cfg.n, rows);
}

fn main() {
    let t0 = Instant::now();
    let text = std::fs::read_to_string("corpus/americo.txt").expect("corpus/americo.txt");
    let ids: Vec<usize> = text.chars().map(sym_id).collect();
    let n = ids.len();
    let train_end = n * 70 / 100;
    let val_end = n * 82 / 100;
    println!("corpus {} chars, alphabet {}, train<{} val<{} test {}",
        n, n_sym(), train_end, val_end, n - val_end);

    // Daily Render->webpage merge (2026-12-29): the Render brains are
    // 128-oscillator NLMS learners; their weights cannot be averaged
    // into the 512+ oscillator ridge webpage brain (different phase
    // keys/features, and an ensemble test on held-out books hurt:
    // webpage 43.1% top-1, +0.2 Render weight 42.7%). The merge is
    // therefore a diet merge: retrain the webpage brain, bigger, on
    // everything Render ingests (24 Gutenberg books, licence-clean
    // feeds, Dolly/OpenAssistant teacher dialogue) plus Aegis and
    // Americo's literature. retrain_daily.py builds the manifest.
    if std::env::args().any(|a| a == "--semantics") {
        let arg = |k: &str| std::env::args().find_map(|a| a.strip_prefix(k).map(|v| v.to_string()));
        let nn: usize = arg("--n=").and_then(|v| v.parse().ok()).unwrap_or(384);
        let stride: usize = arg("--stride=").and_then(|v| v.parse().ok()).unwrap_or(75);
        let decays: Vec<f64> = arg("--decay=").map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(vec![0.75]);
        let books_arg = arg("--books=").unwrap_or_else(|| "all".into());
        let lit = std::fs::read_to_string("corpus/literature-train.txt").unwrap_or_default();
        let lit_ids: Vec<usize> = lit.chars().map(sym_id).collect();
        let freq = word_freq(&lit);
        let all_books = [("tale", "corpus/heldout/tale.txt"), ("northanger", "corpus/heldout/northanger.txt"), ("oliver", "corpus/heldout/oliver.txt")];
        let books: Vec<(&str,&str)> = all_books.iter().cloned().filter(|(b,_)| books_arg=="all" || (books_arg=="val" && *b=="tale") || (books_arg=="test" && *b!="tale")).collect();
        let mut items: Vec<(&str, Vec<Cloze>, Vec<usize>)> = Vec::new();
        for (b, path) in &books {
            let txt = std::fs::read_to_string(path).unwrap_or_default();
            let it = build_cloze(b, &txt, &freq, 400);
            let hids: Vec<usize> = txt.chars().map(sym_id).collect();
            println!("SEMANTICS items {} n={}", b, it.len());
            // frequency baseline
            let fh = it.iter().filter(|x| x.cands.iter().enumerate().max_by_key(|(_,c)| freq.get(*c).copied().unwrap_or(0)).map(|(i,_)| i)==Some(0)).count();
            println!("SEMANTICS baseline freq {} {:.4}", b, fh as f64 / it.len().max(1) as f64);
            items.push((b, it, hids));
        }
        let tng = Instant::now();
        let ng = Ngram::train(&lit_ids);
        for (b, it, _) in &items { println!("SEMANTICS baseline ngram4 {} {:.4} elapsed {:?}", b, ng.cloze_accuracy(it), tng.elapsed()); }
        // Guard (2026-12-31): corpus/literature-train.txt is a local
        // corpus, not in the repo. Without it the word-frequency table
        // is empty, every cloze item list is n=0, and the horizon fit
        // below would run a scalar Cholesky on a zero matrix at
        // dim>10k for hours to measure nothing. Report and stop.
        if lit_ids.is_empty() || items.iter().all(|(_, it, _)| it.is_empty()) {
            println!("SEMANTICS skipped: literature corpus missing or no cloze items (lit_chars={})", lit_ids.len());
            return;
        }
        if std::env::args().any(|a| a == "--horizon") {
            let decay = decays[0];
            let coupling: f64 = arg("--coupling=").and_then(|v| v.parse().ok()).unwrap_or(0.10);
            let quantum: u16 = arg("--quantum=").and_then(|v| v.parse().ok()).unwrap_or(QPAIR | QPAIR2 | QBORN);
            let cfg = Cfg { n: nn, alpha: 2.0, decay_scale: decay, coupling,
                            augment: true, square: true, pair_tri: true,
                            quantum, phase_tokens: true };
            let t1 = Instant::now();
            let ww: f64 = arg("--wordweight=").and_then(|v| v.parse().ok()).unwrap_or(1.0);
            if let Some(prefix) = arg("--dump=") {
                dump_semantics(cfg, &lit_ids, stride, ww, &items, &prefix);
                return;
            }
            if let Some(prefix) = arg("--dump-state=") {
                dump_state(cfg, &lit_ids, stride, ww, &items, &prefix);
                return;
            }
            let (xtx, xty) = collect_horizon(cfg, &lit_ids, stride, 8, ww);
            let ro = Readout::fit(&xtx, &xty, 10.0);
            let ro1 = Readout { w: ro.w.iter().map(|r| r[..n_sym()].to_vec()).collect() };
            for (b, it, hids) in &items {
                let metrics = cloze_horizon_accuracy(cfg, &ro, 8, it);
                let (e1, e5, tot) = eval_stream_stride(cfg, &ro1, hids, 10);
                let ms: Vec<String> = metrics.iter().map(|(k, v)| format!("{}={:.4}", k, v)).collect();
                println!("SEMANTICS-HORIZON n={} stride={} decay={} coupling={} quantum={} wordweight={} {} {} char_top1 {:.4} char_top5 {:.4} scored {} elapsed {:?}",
                    nn, stride, decay, coupling, quantum, ww, b, ms.join(" "), e1, e5, tot, t1.elapsed());
            }
            return;
        }
        for decay in decays {
            let cfg = Cfg { n: nn, alpha: 2.0, decay_scale: decay, coupling: 0.10,
                            augment: true, square: true, pair_tri: true,
                            quantum: QPAIR | QPAIR2 | QBORN, phase_tokens: true };
            let t1 = Instant::now();
            let mut col = Collected { xtx: vec![vec![0.0; cfg.dim()]; cfg.dim()],
                xty: vec![vec![0.0; n_sym()]; cfg.dim()], val_f: vec![], val_t: vec![],
                test_f: vec![], test_t: vec![], dim: cfg.dim(), train_rows: 0 };
            collect_extra_stride(cfg, &lit_ids, lit_ids.len(), stride, &mut col);
            let ro = Readout::fit(&col.xtx, &col.xty, 10.0);
            for (b, it, hids) in &items {
                let metrics = cloze_accuracy(cfg, &ro, it);
                let (e1, e5, tot) = eval_stream_stride(cfg, &ro, hids, 10);
                let ms: Vec<String> = metrics.iter().map(|(k, v)| format!("{}={:.4}", k, v)).collect();
                println!("SEMANTICS n={} stride={} decay={} {} {} char_top1 {:.4} char_top5 {:.4} scored {} elapsed {:?}",
                    nn, stride, decay, b, ms.join(" "), e1, e5, tot, t1.elapsed());
            }
        }
        return;
    }
    if std::env::args().any(|a| a == "--screen-qpair2") {
        // Multi-offset qpair screen (2026-12-29): current winner
        // (qpair+qborn) vs +second offset vs second offset alone.
        // Same split, stride, lambda; validation picks, test reported.
        let stride: usize = std::env::args().find_map(|a| a.strip_prefix("--stride=").and_then(|v| v.parse().ok())).unwrap_or(4);
        let nn: usize = std::env::args().find_map(|a| a.strip_prefix("--n=").and_then(|v| v.parse().ok())).unwrap_or(384);
        let only: Vec<String> = std::env::args().find_map(|a| a.strip_prefix("--only=").map(|v| v.split(',').map(|x| x.to_string()).collect())).unwrap_or_default();
        for (name, q) in [("qpair+qborn", QPAIR | QBORN),
                          ("qpair+qpair2+qborn", QPAIR | QPAIR2 | QBORN),
                          ("qpair2+qborn", QPAIR2 | QBORN)] {
            if !only.is_empty() && !only.iter().any(|o| o == name) { continue; }
            let cfg = Cfg { n: nn, alpha: 2.0, decay_scale: 0.75, coupling: 0.10,
                            augment: true, square: true, pair_tri: true,
                            quantum: q, phase_tokens: true };
            let t1 = Instant::now();
            let col = collect_stride(cfg, &ids, train_end, val_end, stride);
            let ro = Readout::fit(&col.xtx, &col.xty, 10.0);
            let (v1, v5) = accuracy(&ro, &col.val_f, col.dim, &col.val_t);
            let (e1, e5) = accuracy(&ro, &col.test_f, col.dim, &col.test_t);
            println!("SCREEN-QPAIR2 n={} stride={} {:20} q={:2} dim={} weights={} val {:.4}/{:.4} test {:.4}/{:.4} elapsed {:?}",
                nn, stride, name, q, col.dim, col.dim * n_sym(), v1, v5, e1, e5, t1.elapsed());
        }
        return;
    }
    if std::env::args().any(|a| a == "--screen-merge") {
        let stride: usize = std::env::args().find_map(|a| a.strip_prefix("--stride=").and_then(|v| v.parse().ok())).unwrap_or(4);
        for (nn, pt) in [(512usize, false), (512, true), (640, true), (768, true)] {
            let cfg = Cfg { n: nn, alpha: 2.0, decay_scale: 0.75, coupling: 0.10,
                            augment: true, square: true, pair_tri: true,
                            quantum: QPAIR | QBORN, phase_tokens: pt };
            let t1 = Instant::now();
            let col = collect_stride(cfg, &ids, train_end, val_end, stride);
            for lambda in [3.0f64, 10.0] {
                let ro = Readout::fit(&col.xtx, &col.xty, lambda);
                let (v1, v5) = accuracy(&ro, &col.val_f, col.dim, &col.val_t);
                let (e1, e5) = accuracy(&ro, &col.test_f, col.dim, &col.test_t);
                println!("SCREEN-MERGE n={} phase_tokens={} stride={} lambda={} dim={} val {:.4}/{:.4} test {:.4}/{:.4} elapsed {:?}",
                    nn, pt, stride, lambda, col.dim, v1, v5, e1, e5, t1.elapsed());
            }
        }
        return;
    }
    if std::env::args().any(|a| a == "--daily") {
        let arg = |k: &str| std::env::args().find_map(|a| a.strip_prefix(k).map(|v| v.to_string()));
        let nn: usize = arg("--n=").and_then(|v| v.parse().ok()).unwrap_or(640);
        let lambda: f64 = arg("--lambda=").and_then(|v| v.parse().ok()).unwrap_or(10.0);
        let manifest = arg("--manifest=").unwrap_or_else(|| "corpus/daily-manifest.tsv".into());
        // Multi-offset qpair shipped 2026-12-29 (screen-qpair2):
        // 384 val +1.09/test +0.90, 640 val +0.25/test +0.80 top-1.
        // --quantum= selects readout flags (default production 19);
        // retrain_daily.py passes PF_QUANTUM through and its held-out
        // regression guard decides whether the brain embeds.
        let quantum: u16 = arg("--quantum=").and_then(|v| v.parse().ok())
            .unwrap_or(QPAIR | QPAIR2 | QBORN);
        let cfg = Cfg { n: nn, alpha: 2.0, decay_scale: 0.75, coupling: 0.10,
                        augment: true, square: true, pair_tri: true,
                        quantum, phase_tokens: true };
        let d = cfg.dim();
        // Dual-ridge dump (2026-12-30): PF_DUAL_DUMP=1 writes train
        // and held-out feature rows for dual_ridge.py instead of
        // accumulating the infeasible primal XtX at dim=19041.
        // PF_DUAL_PREFIX sets the output prefix (default
        // corpus/dual), PF_DUAL_KEEP_FRAC the evenly spaced share
        // of eligible train rows to keep (default 1). Held-out rows
        // are always dumped in full, one file pair per entry.
        if std::env::var("PF_DUAL_DUMP").map(|v| v != "0" && !v.is_empty()).unwrap_or(false) {
            use std::io::Write as _;
            let prefix = std::env::var("PF_DUAL_PREFIX")
                .unwrap_or_else(|_| "corpus/dual".into());
            let keep_frac: f64 = std::env::var("PF_DUAL_KEEP_FRAC")
                .ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);
            let keep_frac = keep_frac.clamp(1e-9, 1.0);
            if let Some(parent) = std::path::Path::new(&prefix).parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).unwrap();
                }
            }
            let mut feat_out = std::io::BufWriter::with_capacity(1 << 20,
                std::fs::File::create(format!("{}-train.f32", prefix)).unwrap());
            let mut target_out = std::io::BufWriter::with_capacity(1 << 16,
                std::fs::File::create(format!("{}-train.targets.u8", prefix)).unwrap());
            let (mut diet_chars, mut eligible, mut train_rows) = (0usize, 0u64, 0usize);
            let mut entries: Vec<String> = Vec::new();
            for line in std::fs::read_to_string(&manifest).expect("manifest").lines() {
                let parts: Vec<&str> = line.split('\t').collect();
                if parts.len() < 3 || parts[0].starts_with('#') { continue; }
                let stride: usize = parts[0].parse().unwrap_or(1);
                let cap: usize = parts[2].parse().unwrap_or(usize::MAX);
                let txt = std::fs::read_to_string(parts[1]).unwrap_or_default();
                let fids: Vec<usize> = txt.chars().take(cap).map(sym_id).collect();
                diet_chars += fids.len();
                let tt = Instant::now();
                let (elig, rows) = dump_rows_stride(cfg, &fids, fids.len(), stride,
                    keep_frac, &mut eligible, &mut feat_out, &mut target_out);
                train_rows += rows;
                println!("DUAL diet {} chars={} stride={} eligible={} rows={} elapsed {:?}",
                    parts[1], fids.len(), stride, elig, rows, tt.elapsed());
                entries.push(format!(
                    "{{\"path\":{:?},\"stride\":{},\"chars\":{},\"eligible\":{},\"rows\":{}}}",
                    parts[1], stride, fids.len(), elig, rows));
            }
            feat_out.flush().unwrap(); target_out.flush().unwrap();
            drop(feat_out); drop(target_out);
            let mut held_entries: Vec<String> = Vec::new();
            if let Ok(hm) = std::fs::read_to_string("corpus/heldout-manifest.tsv") {
                for (hi, line) in hm.lines().enumerate() {
                    let parts: Vec<&str> = line.split('\t').collect();
                    if parts.len() < 2 { continue; }
                    let stride: usize = parts[0].parse().unwrap_or(10);
                    let txt = std::fs::read_to_string(parts[1]).unwrap_or_default();
                    let hids: Vec<usize> = txt.chars().map(sym_id).collect();
                    let mut hf = std::io::BufWriter::with_capacity(1 << 20,
                        std::fs::File::create(format!("{}-heldout{}.f32", prefix, hi)).unwrap());
                    let mut ht = std::io::BufWriter::with_capacity(1 << 16,
                        std::fs::File::create(format!("{}-heldout{}.targets.u8", prefix, hi)).unwrap());
                    let mut heligible = 0u64;
                    let (_elig, rows) = dump_rows_stride(cfg, &hids, hids.len(), stride,
                        1.0, &mut heligible, &mut hf, &mut ht);
                    hf.flush().unwrap(); ht.flush().unwrap();
                    println!("DUAL heldout {} chars={} stride={} rows={}",
                        parts[1], hids.len(), stride, rows);
                    held_entries.push(format!(
                        "{{\"path\":{:?},\"stride\":{},\"chars\":{},\"rows\":{},\"index\":{}}}",
                        parts[1], stride, hids.len(), rows, hi));
                }
            }
            let meta = format!(
                "{{\"alphabet\":{:?},\"n\":{},\"alpha\":{},\"decay_scale\":{},\"coupling\":{},\"augment\":{},\"square\":{},\"pair_tri\":{},\"quantum\":{},\"phase_tokens\":true,\"dim\":{},\"n_sym\":{},\"lambda\":{},\"diet_chars\":{},\"eligible_rows\":{},\"train_rows\":{},\"keep_frac\":{},\"entries\":[{}],\"heldout\":[{}]}}",
                ALPHABET, cfg.n, cfg.alpha, cfg.decay_scale, cfg.coupling, cfg.augment,
                cfg.square, cfg.pair_tri, cfg.quantum, d, n_sym(), lambda,
                diet_chars, eligible, train_rows, keep_frac,
                entries.join(","), held_entries.join(","));
            std::fs::write(format!("{}-meta.json", prefix), &meta).unwrap();
            println!("DUAL meta {}-meta.json n={} dim={} diet_chars={} eligible={} train_rows={} keep_frac={} elapsed {:?}",
                prefix, nn, d, diet_chars, eligible, train_rows, keep_frac, t0.elapsed());
            return;
        }
        let mut col = Collected { xtx: vec![vec![0.0; d]; d],
            xty: vec![vec![0.0; n_sym()]; d], val_f: vec![], val_t: vec![],
            test_f: vec![], test_t: vec![], dim: d, train_rows: 0 };
        let mut diet_chars = 0usize; let mut est_rows = 0usize;
        for line in std::fs::read_to_string(&manifest).expect("manifest").lines() {
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() < 3 || parts[0].starts_with('#') { continue; }
            let stride: usize = parts[0].parse().unwrap_or(1);
            let cap: usize = parts[2].parse().unwrap_or(usize::MAX);
            let txt = std::fs::read_to_string(parts[1]).unwrap_or_default();
            let fids: Vec<usize> = txt.chars().take(cap).map(sym_id).collect();
            diet_chars += fids.len();
            est_rows += fids.len() / stride.max(1);
            let tt = Instant::now();
            collect_extra_stride(cfg, &fids, fids.len(), stride, &mut col);
            println!("DAILY diet {} chars={} stride={} elapsed {:?}", parts[1], fids.len(), stride, tt.elapsed());
        }
        let ro = Readout::fit(&col.xtx, &col.xty, lambda);
        // Held-out evaluation files listed in corpus/heldout-manifest.tsv
        // (never in the diet manifest): stride<TAB>path.
        let mut eval_json = String::new();
        if let Ok(hm) = std::fs::read_to_string("corpus/heldout-manifest.tsv") {
            for line in hm.lines() {
                let parts: Vec<&str> = line.split('\t').collect();
                if parts.len() < 2 { continue; }
                let stride: usize = parts[0].parse().unwrap_or(10);
                let txt = std::fs::read_to_string(parts[1]).unwrap_or_default();
                let hids: Vec<usize> = txt.chars().map(sym_id).collect();
                let (e1, e5, tot) = eval_stream_stride(cfg, &ro, &hids, stride);
                println!("DAILY heldout {} top1 {:.4} top5 {:.4} scored {}", parts[1], e1, e5, tot);
                if !eval_json.is_empty() { eval_json.push(','); }
                eval_json.push_str(&format!("{:?}:[{:.4},{:.4},{}]", parts[1], e1, e5, tot));
            }
        }
        for prompt in ["hello my friend", "aegis blocks ", "user: hello\nassistant: "] {
            let mut b = Bridge::new(cfg); let mut f = vec![];
            for c in prompt.chars() { f = b.step(sym_id(c)); }
            let mut out = String::from(prompt);
            let mut rng: u64 = 0x9e3779b9;
            for _ in 0..160 {
                let sc = ro.scores(&f);
                let mut idx: Vec<usize> = (0..sc.len()).collect();
                idx.sort_by(|&x, &y| sc[y].partial_cmp(&sc[x]).unwrap());
                let mx = sc[idx[0]];
                let ex: Vec<f64> = idx[..5].iter().map(|&i| ((sc[i] - mx) / 0.15).exp()).collect();
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                let mut r = (rng % 100000) as f64 / 100000.0 * ex.iter().sum::<f64>();
                let mut pick = idx[0];
                for j in 0..5 { r -= ex[j]; if r <= 0.0 { pick = idx[j]; break; } }
                out.push(id_sym(pick)); f = b.step(pick);
            }
            println!("[daily sampled] {}", out.replace('\n', "\\n"));
        }
        let scale = ro.w.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs())) / 127.0;
        let bytes: Vec<u8> = ro.w.iter().flatten()
            .map(|v| ((v / scale).round().clamp(-127.0, 127.0) as i8) as u8).collect();
        let trained_unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let json = format!(
            "{{\"alphabet\":{:?},\"n\":{},\"alpha\":{},\"decay_scale\":{},\"coupling\":{},\"augment\":{},\"square\":{},\"pair_tri\":{},\"quantum\":{},\"phase_tokens\":true,\"scale\":{},\"weights_b64\":\"{}\",\"diet_chars\":{},\"est_train_rows\":{},\"lambda\":{},\"trained_unix\":{},\"heldout\":{{{}}}}}",
            ALPHABET, cfg.n, cfg.alpha, cfg.decay_scale, cfg.coupling, cfg.augment,
            cfg.square, cfg.pair_tri, cfg.quantum, scale, b64(&bytes),
            diet_chars, est_rows, lambda, trained_unix, eval_json);
        std::fs::write("weights.json", &json).unwrap();
        println!("DAILY weights.json {} bytes (int8 readout {} weights) n={} dim={} diet_chars={} est_rows={} elapsed {:?}",
            json.len(), bytes.len(), nn, d, diet_chars, est_rows, t0.elapsed());
        return;
    }
    if std::env::args().any(|a| a.starts_with("--quantum")) {
        // AERA Quantum integration benchmark (2026-12-29): winner cfg
        // (512 osc, z^2, pair/trigram, lambda=10) +/- quantum flags.
        // --quantum-screen: train stride 2. --quantum: full train.
        // Validation picks; test reported for baseline + best quantum.
        let stride = if std::env::args().any(|a| a.starts_with("--quantum-screen")) { 2 } else { 1 };
        let only: Vec<String> = std::env::args().find(|a| a.contains('='))
            .map(|a| a.split('=').nth(1).unwrap_or("").split(',').map(|x| x.to_string()).collect())
            .unwrap_or_default();
        let variants: &[(&str, u16)] = &[
            ("baseline", 0), ("qpair", QPAIR), ("qborn", QBORN),
            ("qhad", QHAD), ("qpair+qborn", QPAIR | QBORN),
            ("qent", QENT), ("qent+qpair", QENT | QPAIR),
            ("qent+qpair+qborn", QENT | QPAIR | QBORN),
        ];
        let mut results: Vec<(&str, u16, f64, f64, f64, f64)> = Vec::new();
        for &(name, q) in variants {
            if !only.is_empty() && !only.iter().any(|o| o == name) { continue; }
            let cfg = Cfg { n: 512, alpha: 2.0, decay_scale: 0.75, coupling: 0.10,
                            augment: true, square: true, pair_tri: true, quantum: q, phase_tokens: false };
            let col = collect_stride(cfg, &ids, train_end, val_end, stride);
            let ro = Readout::fit(&col.xtx, &col.xty, 10.0);
            let (v1, v5) = accuracy(&ro, &col.val_f, col.dim, &col.val_t);
            let (t1, t5) = accuracy(&ro, &col.test_f, col.dim, &col.test_t);
            println!("QUANTUM stride={} {:12} q={:2} dim={} val top1 {:.4} top5 {:.4} test top1 {:.4} top5 {:.4} elapsed {:?}",
                stride, name, q, col.dim, v1, v5, t1, t5, t0.elapsed());
            results.push((name, q, v1, v5, t1, t5));
        }
        if results.len() < 2 { return; }
        let base = results[0];
        let best_q = results[1..].iter().max_by(|a, b| a.2.partial_cmp(&b.2).unwrap()).unwrap();
        println!("QUANTUM SUMMARY stride={} baseline val {:.4} test {:.4} | best quantum {} val {:.4} test {:.4} | val delta {:+.4} test delta {:+.4}",
            stride, base.2, base.4, best_q.0, best_q.2, best_q.4, best_q.2 - base.2, best_q.4 - base.4);
        return;
    }

    if std::env::args().any(|a| a == "--final-only") {
        // Webpage brain only: winner cfg, Aegis all + literature strided.
        let cfg = Cfg { n: 512, alpha: 2.0, decay_scale: 0.75, coupling: 0.10,
                        augment: true, square: true, pair_tri: true, quantum: QPAIR | QBORN, phase_tokens: false };
        let mut full = collect(cfg, &ids, n, n);
        println!("aegis collected {:?}", t0.elapsed());
        for path in ["corpus/literature-train.txt", "corpus/literature-test.txt"] {
            let txt = std::fs::read_to_string(path).unwrap_or_default();
            let lids: Vec<usize> = txt.chars().map(sym_id).collect();
            collect_extra_stride(cfg, &lids, lids.len(), 25, &mut full);
            println!("{} {} chars collected {:?}", path, lids.len(), t0.elapsed());
        }
        let ro = Readout::fit(&full.xtx, &full.xty, 10.0);
        for prompt in ["aegis blocks ", "it is a truth universally "] {
            let mut b = Bridge::new(cfg); let mut f = vec![];
            for c in prompt.chars() { f = b.step(sym_id(c)); }
            let mut out = String::from(prompt);
            let mut rng: u64 = 0x9e3779b9;
            for _ in 0..200 {
                let sc = ro.scores(&f);
                let mut idx: Vec<usize> = (0..sc.len()).collect();
                idx.sort_by(|&x, &y| sc[y].partial_cmp(&sc[x]).unwrap());
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                let pick = idx[(rng % 3) as usize];
                out.push(id_sym(pick)); f = b.step(pick);
            }
            println!("[final sampled] {}", out.replace('\n', "\\n"));
        }
        let scale = ro.w.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs())) / 127.0;
        let bytes: Vec<u8> = ro.w.iter().flatten()
            .map(|v| ((v / scale).round().clamp(-127.0, 127.0) as i8) as u8).collect();
        let json = format!(
            "{{\"alphabet\":{:?},\"n\":{},\"alpha\":{},\"decay_scale\":{},\"coupling\":{},\"augment\":{},\"square\":{},\"pair_tri\":{},\"quantum\":{},\"scale\":{},\"weights_b64\":\"{}\",\"test_top1\":0.5506,\"test_top5\":0.7788,\"lit_test_top1\":0.4397,\"lit_test_top5\":0.7689}}",
            ALPHABET, cfg.n, cfg.alpha, cfg.decay_scale, cfg.coupling, cfg.augment,
            cfg.square, cfg.pair_tri, cfg.quantum, scale, b64(&bytes));
        std::fs::write("weights.json", &json).unwrap();
        println!("weights.json {} bytes (int8 readout {} weights), elapsed {:?}",
            json.len(), bytes.len(), t0.elapsed());
        return;
    }

    // Baselines first — the bar to beat.
    for order in [0usize, 1, 2, 3, 4] {
        println!("{}-gram test top1 {:.4}", order + 1,
            ngram_accuracy(&ids, order, train_end, val_end));
    }

    // Head-start sweep (2026-12-29): larger reservoirs, stronger
    // injection, z^2 phase-doubled features, pair/trigram token
    // patterns, and extra training-only book text. Validation picks
    // the winner; test touched once.
    let extra_text = std::fs::read_to_string("corpus/extra.txt").unwrap_or_default();
    let extra_ids: Vec<usize> = extra_text.chars().map(sym_id).collect();
    println!("extra training-only corpus {} chars", extra_ids.len());
    let mut best: Option<(f64, Cfg, f64, Collected, usize)> = None;
    // (n, alpha, decay, square, pair_tri, extra_cap)
    let winner_only = std::env::args().any(|a| a == "--winner-only" || a == "--lit-only");
    let sweep: &[(usize, f64, f64, bool, bool, usize)] = if winner_only {
        if std::env::args().any(|a| a == "--lit-only") { &[(512, 2.0, 0.75, true, true, 0)] } else { &[(512, 2.0, 0.75, true, false, 0), (512, 2.0, 0.75, true, true, 0)] }
    } else { &[
        (128usize, 2.0f64, 0.75f64, false, false, 0usize),
        (256, 2.0, 0.75, false, false, 0),
        (256, 3.0, 0.9, true, false, 0),
        (384, 2.0, 0.75, true, false, 0),
        (384, 3.0, 0.9, true, true, 0),
        (512, 3.0, 0.9, true, false, 0),
        (512, 2.0, 0.75, true, false, 0),
        (512, 2.0, 0.75, true, true, 0),
    ] };
    for &(nn, alpha, decay_scale, square, pair_tri, extra_cap) in sweep {
        let cfg = Cfg { n: nn, alpha, decay_scale, coupling: 0.10, augment: true, square, pair_tri, quantum: 0, phase_tokens: false };
        let mut col = collect(cfg, &ids, train_end, val_end);
        if extra_cap > 0 { collect_extra(cfg, &extra_ids, extra_cap, &mut col); }
        let mut cfg_best = (0.0f64, 3.0f64);
        for &lambda in &[1.0f64, 3.0, 10.0] {
            let ro = Readout::fit(&col.xtx, &col.xty, lambda);
            let (v1, v5) = accuracy(&ro, &col.val_f, col.dim, &col.val_t);
            println!("n={} alpha={} decay={} square={} pair_tri={} extra={} lambda={} val top1 {:.4} top5 {:.4}",
                nn, alpha, decay_scale, square, pair_tri, extra_cap, lambda, v1, v5);
            if v1 > cfg_best.0 { cfg_best = (v1, lambda); }
        }
        if best.as_ref().map_or(true, |(b, ..)| cfg_best.0 > *b) {
            best = Some((cfg_best.0, cfg, cfg_best.1, col, extra_cap));
        }
    }
    let (v1, cfg, lambda, col, extra_cap) = best.unwrap();
    let ro = Readout::fit(&col.xtx, &col.xty, lambda);
    let (t1, t5) = accuracy(&ro, &col.test_f, col.dim, &col.test_t);
    println!("\nWINNER n={} alpha={} decay={} square={} pair_tri={} extra={} lambda={} val {:.4} TEST top1 {:.4} top5 {:.4}",
        cfg.n, cfg.alpha, cfg.decay_scale, cfg.square, cfg.pair_tri, extra_cap, lambda, v1, t1, t5);

    // Phase-decode check: scores -> phasor pattern -> nearest symbol.
    let br = Bridge::new(cfg);
    let (mut agree, mut phase_hit) = (0usize, 0usize);
    for (r, &t) in col.test_t.iter().enumerate() {
        let f: Vec<f64> = col.test_f[r*col.dim..(r+1)*col.dim].iter().map(|v| *v as f64).collect();
        let s = ro.scores(&f);
        let argmax = (0..s.len()).max_by(|&x, &y| s[x].partial_cmp(&s[y]).unwrap()).unwrap();
        let (pr, pi) = br.pattern_from_scores(&s);
        let dec = br.decode_pattern(&pr, &pi);
        if dec == argmax { agree += 1; }
        if dec == t { phase_hit += 1; }
    }
    println!("phase-pattern decode: agrees with argmax {:.4}, test top1 {:.4}",
        agree as f64 / col.test_t.len() as f64, phase_hit as f64 / col.test_t.len() as f64);

    // Literature phase: real material, licence-clean (corpus/SOURCES.md).
    // 3.4M chars: Gutenberg public-domain classics + Americo's own
    // modern books. Held-out test = every 10th 2000-char chunk.
    let lit_train_text = std::fs::read_to_string("corpus/literature-train.txt").unwrap_or_default();
    let lit_test_text = std::fs::read_to_string("corpus/literature-test.txt").unwrap_or_default();
    let lit_train: Vec<usize> = lit_train_text.chars().map(sym_id).collect();
    let lit_test: Vec<usize> = lit_test_text.chars().map(sym_id).collect();
    println!("\nliterature corpus train {} test {} chars", lit_train.len(), lit_test.len());
    if !lit_train.is_empty() {
        let mut combined = lit_train.clone(); combined.extend_from_slice(&lit_test);
        for order in [1usize, 2, 3, 4] {
            println!("literature {}-gram test top1 {:.4}", order + 1,
                ngram_accuracy(&combined, order, lit_train.len(), lit_train.len()));
        }
        // Train winner architecture on literature only, strided readout.
        let mut lit_col = Collected { xtx: vec![vec![0.0; cfg.dim()]; cfg.dim()],
            xty: vec![vec![0.0; n_sym()]; cfg.dim()], val_f: vec![], val_t: vec![],
            test_f: vec![], test_t: vec![], dim: cfg.dim(), train_rows: 0 };
        collect_extra_stride(cfg, &lit_train, lit_train.len(), 25, &mut lit_col);
        let lit_ro = Readout::fit(&lit_col.xtx, &lit_col.xty, lambda);
        let (l1, l5) = eval_stream(cfg, &lit_ro, &lit_test);
        println!("LITERATURE model (winner cfg, stride 25) held-out TEST top1 {:.4} top5 {:.4}", l1, l5);
        let (x1, x5) = eval_stream(cfg, &lit_ro, &ids[val_end..]);
        println!("literature model on Aegis test slice top1 {:.4} top5 {:.4}", x1, x5);
        let (y1, y5) = eval_stream(cfg, &ro, &lit_test);
        println!("Aegis model on literature test top1 {:.4} top5 {:.4}", y1, y5);
    }

    // Generation sample (greedy + sampled), honest gibberish check.
    let mut rng: u64 = 0x12345678;
    let mut next_rand = move || { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        (rng >> 11) as f64 / (1u64 << 53) as f64 };
    for mode in ["greedy", "sampled"] {
        let mut b = Bridge::new(cfg);
        let prompt = "aegis blocks ";
        let mut f = vec![];
        for c in prompt.chars() { f = b.step(sym_id(c)); }
        let mut out = String::from(prompt);
        for _ in 0..220 {
            let s = ro.scores(&f);
            let pick = if mode == "greedy" {
                (0..s.len()).max_by(|&x, &y| s[x].partial_cmp(&s[y]).unwrap()).unwrap()
            } else {
                let mx = s.iter().cloned().fold(f64::MIN, f64::max);
                let mut sorted = s.clone(); sorted.sort_by(|a,b| b.partial_cmp(a).unwrap()); let kth = sorted[4];
                let ex: Vec<f64> = s.iter().map(|v| if *v >= kth { ((v - mx) / 0.15).exp() } else { 0.0 }).collect();
                let tot: f64 = ex.iter().sum();
                let mut r = next_rand() * tot; let mut p = 0;
                for (i, e) in ex.iter().enumerate() { r -= e; if r <= 0.0 { p = i; break; } }
                p
            };
            out.push(id_sym(pick));
            f = b.step(pick);
        }
        println!("\n[{}] {}", mode, out.replace('\n', "\\n"));
    }

    // Final webpage model: retrain on ALL data, int8-quantise readout.
    let mut full = collect(cfg, &ids, n, n);
    if extra_cap > 0 { collect_extra(cfg, &extra_ids, extra_cap, &mut full); }
    // Final webpage brain: Aegis text + all literature (train+test,
    // strided) so it has read real books, not only docs/code.
    if !lit_train.is_empty() {
        collect_extra_stride(cfg, &lit_train, lit_train.len(), 25, &mut full);
        collect_extra_stride(cfg, &lit_test, lit_test.len(), 25, &mut full);
    }
    let ro_full = Readout::fit(&full.xtx, &full.xty, lambda);
    let scale = ro_full.w.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs())) / 127.0;
    let bytes: Vec<u8> = ro_full.w.iter().flatten()
        .map(|v| ((v / scale).round().clamp(-127.0, 127.0) as i8) as u8).collect();
    let json = format!(
        "{{\"alphabet\":{:?},\"n\":{},\"alpha\":{},\"decay_scale\":{},\"coupling\":{},\"augment\":{},\"square\":{},\"pair_tri\":{},\"quantum\":{},\"scale\":{},\"weights_b64\":\"{}\",\"test_top1\":{:.4},\"test_top5\":{:.4}}}",
        ALPHABET, cfg.n, cfg.alpha, cfg.decay_scale, cfg.coupling, cfg.augment, cfg.square, cfg.pair_tri, cfg.quantum, scale, b64(&bytes), t1, t5);
    std::fs::write("weights.json", &json).unwrap();
    println!("\nweights.json {} bytes (int8 readout {} weights), elapsed {:?}",
        json.len(), bytes.len(), t0.elapsed());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_dump_rows_stride() {
        // Dump alignment matches collect_extra_stride: warm-up 200,
        // feature after ids[t], target ids[t+1]; keep_frac thins
        // eligible rows evenly and deterministically.
        let cfg = Cfg { n: 64, alpha: 2.0, decay_scale: 0.75, coupling: 0.1,
                        augment: true, square: true, pair_tri: true,
                        quantum: QPAIR | QPAIR2 | QBORN, phase_tokens: true };
        let ids: Vec<usize> = "the quick brown fox jumps over the lazy dog. "
            .repeat(30).chars().map(sym_id).collect();
        let (mut feats, mut targets) = (Vec::new(), Vec::new());
        let mut eligible = 0u64;
        let (elig, rows) = dump_rows_stride(cfg, &ids, ids.len(), 2, 0.5,
            &mut eligible, &mut feats, &mut targets);
        let expect_elig = (200..ids.len() - 1).filter(|t| t % 2 == 0).count();
        assert_eq!(elig, expect_elig);
        assert_eq!(eligible as usize, expect_elig);
        assert!(rows >= expect_elig / 2 && rows <= expect_elig / 2 + 1);
        assert_eq!(feats.len(), rows * cfg.dim() * 4);
        assert_eq!(targets.len(), rows);
        // First kept row is the second eligible row (t=202 at
        // stride 2, keep_frac 0.5): target ids[203].
        assert_eq!(targets[0] as usize, ids[203]);
        assert!(feats.chunks_exact(4).all(|b| f32::from_le_bytes(
            [b[0], b[1], b[2], b[3]]).is_finite()));
    }
    #[test]
    fn projection_and_tuple_readout_features() {
        // QPROJ/QTRI/QQUAD/QQUINT (2026-12-30): dim accounting,
        // finite, deterministic, context-sensitive.
        for (q, extra) in [(QPROJ, 4224), (QTRI, 4000), (QQUAD, 4000),
                           (QQUINT, 4000), (QPROJ | QTRI, 8224)] {
            let cfg = Cfg { n: 128, alpha: 2.0, decay_scale: 0.75, coupling: 0.1,
                            augment: true, square: true, pair_tri: true,
                            quantum: QPAIR | QPAIR2 | QBORN | q, phase_tokens: true };
            let run = |txt: &str| { let mut b = Bridge::new(cfg);
                let mut f = vec![]; for c in txt.chars() { f = b.step(sym_id(c)); } f };
            let a = run("phase forge"); let b = run("phase forge"); let c = run("other text!");
            assert_eq!(a.len(), cfg.dim());
            assert_eq!(cfg.dim(), 11 * 128 + 1 + extra);
            assert!(a.iter().all(|x| x.is_finite()));
            assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-12));
            assert!(a.iter().zip(&c).any(|(x, y)| (x - y).abs() > 1e-6));
        }
        // tuple indices distinct within a tuple
        for ord in [3usize, 4, 5] {
            for t in 0..100 {
                let idx: Vec<usize> = (0..ord).map(|k| tuple_index(t, k, ord, 640)).collect();
                let mut u = idx.clone(); u.sort(); u.dedup();
                assert_eq!(u.len(), ord, "tuple {} order {} collides", t, ord);
            }
        }
    }
    #[test]
    fn codebook_round_trip() {
        // Every symbol's own pattern decodes back to itself, exactly.
        let br = Bridge::new(Cfg { n: 64, alpha: 0.7, decay_scale: 0.2, coupling: 0.1, augment: false, square: false, pair_tri: false, quantum: 0, phase_tokens: false });
        for s in 0..n_sym() {
            assert_eq!(br.decode_pattern(&br.code_r[s], &br.code_i[s]), s);
        }
    }
    #[test]
    fn phase_sum_tokens_are_context_sensitive() {
        // Pair/trigram phase = sum of symbol phases: same final symbol
        // in different contexts must land in different reservoir states,
        // and the same context must reproduce exactly.
        let cfg = Cfg { n: 64, alpha: 2.0, decay_scale: 0.75, coupling: 0.1,
                        augment: true, square: true, pair_tri: true,
                        quantum: QPAIR | QBORN, phase_tokens: true };
        let run = |txt: &str| { let mut b = Bridge::new(cfg);
            let mut f = vec![]; for c in txt.chars() { f = b.step(sym_id(c)); } f };
        let a = run("the cat"); let b = run("the cat"); let c = run("a dog");
        assert_eq!(a.len(), cfg.dim());
        assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-12));
        assert!(a.iter().zip(&c).any(|(x, y)| (x - y).abs() > 1e-6));
    }
    #[test]
    fn codebook_patterns_are_distinct() {
        // Cross-correlation well below self-correlation (= n).
        let br = Bridge::new(Cfg { n: 64, alpha: 0.7, decay_scale: 0.2, coupling: 0.1, augment: false, square: false, pair_tri: false, quantum: 0, phase_tokens: false });
        for a in 0..n_sym() { for b in 0..n_sym() { if a != b {
            let mut acc = 0.0;
            for i in 0..64 { acc += br.code_r[a][i] * br.code_r[b][i] + br.code_i[a][i] * br.code_i[b][i]; }
            assert!(acc.abs() < 32.0, "symbols {} {} too similar: {}", a, b, acc);
        } } }
    }
    #[test]
    fn context_changes_state() {
        // Same last symbol, different history -> different phase state.
        let cfg = Cfg { n: 64, alpha: 0.7, decay_scale: 0.2, coupling: 0.1, augment: false, square: false, pair_tri: false, quantum: 0, phase_tokens: false };
        let mut b1 = Bridge::new(cfg); let mut b2 = Bridge::new(cfg);
        let mut f1 = vec![]; let mut f2 = vec![];
        for c in "the cat sat".chars() { f1 = b1.step(sym_id(c)); }
        for c in "a dog ran!!".chars() { f2 = b2.step(sym_id(c)); }
        let dist: f64 = f1.iter().zip(&f2).map(|(x, y)| (x - y).powi(2)).sum::<f64>().sqrt();
        assert!(dist > 0.5);
    }
    #[test]
    fn square_and_token_features() {
        let cfg = Cfg { n: 64, alpha: 2.0, decay_scale: 0.75, coupling: 0.1, augment: true, square: true, pair_tri: true, quantum: 0, phase_tokens: false };
        assert_eq!(cfg.dim(), 6 * 64 + 1);
        let mut b = Bridge::new(cfg);
        let mut f = vec![];
        for c in "phase forge".chars() { f = b.step(sym_id(c)); }
        assert_eq!(f.len(), cfg.dim());
        // token patterns deterministic and distinct from symbol patterns
        let (r1, _) = token_pattern(1234, 64); let (r2, _) = token_pattern(1234, 64);
        assert_eq!(r1, r2);
    }
    #[test]
    fn quantum_features_and_entangling() {
        // AERA Quantum flags: feature length matches dim for every
        // combination; entangling coupling changes the phase state.
        for q in [0u16, QPAIR, QBORN, QHAD, QPAIR | QBORN, QENT, QENT | QPAIR,
                  QPAIR | QBORN | QHAD | QENT, QPAIR | QPAIR2 | QBORN, QPAIR2 | QBORN,
                  QMULTI, QPAIR | QPAIR2 | QBORN | QMULTI, QPAIR | QPAIR2 | QBORN | QENT] {
            let cfg = Cfg { n: 64, alpha: 2.0, decay_scale: 0.75, coupling: 0.1,
                            augment: true, square: true, pair_tri: true, quantum: q, phase_tokens: false };
            let mut b = Bridge::new(cfg);
            let mut f = vec![];
            for c in "phase forge quantum".chars() { f = b.step(sym_id(c)); }
            assert_eq!(f.len(), cfg.dim(), "q={}", q);
            assert!(f.iter().all(|v| v.is_finite()));
        }
        let base = Cfg { n: 64, alpha: 2.0, decay_scale: 0.75, coupling: 0.1,
                         augment: true, square: true, pair_tri: true, quantum: 0, phase_tokens: false };
        let ent = Cfg { quantum: QENT, ..base };
        let (mut b1, mut b2) = (Bridge::new(base), Bridge::new(ent));
        let (mut f1, mut f2) = (vec![], vec![]);
        for c in "entanglement couples phases".chars() {
            f1 = b1.step(sym_id(c)); f2 = b2.step(sym_id(c));
        }
        let dist: f64 = f1.iter().zip(&f2).map(|(x, y)| (x - y).powi(2)).sum::<f64>().sqrt();
        assert!(dist > 0.1, "qent dist {}", dist);
        // Multi-hop coupling changes state, adds no features.
        let multi = Cfg { quantum: QMULTI, ..base };
        assert_eq!(multi.dim(), base.dim());
        let (mut b1, mut b2) = (Bridge::new(base), Bridge::new(multi));
        let (mut f1, mut f2) = (vec![], vec![]);
        for c in "multi hop couples timescales".chars() {
            f1 = b1.step(sym_id(c)); f2 = b2.step(sym_id(c));
        }
        let dist: f64 = f1.iter().zip(&f2).map(|(x, y)| (x - y).powi(2)).sum::<f64>().sqrt();
        assert!(dist > 0.1, "qmulti dist {}", dist);
    }
    #[test]
    fn learns_a_pattern() {
        // Train on a repeating pattern; next-char accuracy must be high.
        let text: String = "phase forge learns ".repeat(400);
        let ids: Vec<usize> = text.chars().map(sym_id).collect();
        let cfg = Cfg { n: 64, alpha: 0.7, decay_scale: 0.2, coupling: 0.1, augment: false, square: false, pair_tri: false, quantum: 0, phase_tokens: false };
        let col = collect(cfg, &ids, ids.len() * 70 / 100, ids.len() * 82 / 100);
        let ro = Readout::fit(&col.xtx, &col.xty, 3.0);
        let (t1, _) = accuracy(&ro, &col.test_f, col.dim, &col.test_t);
        assert!(t1 > 0.85, "pattern accuracy {}", t1);
    }
    #[test]
    fn semantic_cloze_and_horizon() {
        // Cloze items: 4 candidates, true word first, deterministic.
        let train: String = "the king ruled the country and the queen loved the people of the country. ".repeat(60);
        let freq = word_freq(&train);
        let book: String = format!("{} the king ruled the country again and again.", "word ".repeat(60));
        let items = build_cloze("test", &book, &freq, 10);
        assert!(!items.is_empty());
        assert!(items.iter().all(|i| i.cands.len() == 4 && i.cands[0] == i.word));
        // Horizon readout trains and scores in [0,1].
        let ids: Vec<usize> = train.chars().map(sym_id).collect();
        let cfg = Cfg { n: 32, alpha: 2.0, decay_scale: 0.75, coupling: 0.1,
                        augment: true, square: true, pair_tri: true,
                        quantum: QPAIR | QBORN, phase_tokens: true };
        let (xtx, xty) = collect_horizon(cfg, &ids, 5, 8, 5.0);
        assert_eq!(xty[0].len(), 8 * n_sym());
        let ro = Readout::fit(&xtx, &xty, 10.0);
        let metrics = cloze_horizon_accuracy(cfg, &ro, 8, &items);
        assert!(metrics.iter().all(|(_, v)| (0.0..=1.0).contains(v)));
    }
}
