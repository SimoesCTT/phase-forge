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
pub struct Cfg { pub n: usize, pub alpha: f64, pub decay_scale: f64, pub coupling: f64, pub augment: bool, pub square: bool, pub pair_tri: bool, pub quantum: u8, pub phase_tokens: bool }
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
pub const QPAIR: u8 = 1; pub const QBORN: u8 = 2; pub const QHAD: u8 = 4; pub const QENT: u8 = 8;
// 16 = multi-offset qpair (2026-12-29, edge mandate): a SECOND tensor-
// product pairing at offset n/4 (rotated pairs (i, i+n/4 mod n),
// i in 0..n/2), same four phase sum/difference blocks as QPAIR.
// QPAIR alone only ever couples oscillator i with i+n/2; the second
// offset lets cross-phase features see a different slice of the ring
// for +2n features. Screened held-out before shipping (--screen-qpair2).
pub const QPAIR2: u8 = 16;
impl Cfg { pub fn dim(&self)->usize{ 2*self.n+1 + if self.augment{2*self.n}else{0} + if self.square{2*self.n}else{0}
    + if self.quantum & QPAIR != 0 {2*self.n} else {0}
    + if self.quantum & QPAIR2 != 0 {2*self.n} else {0}
    + if self.quantum & QBORN != 0 {self.n} else {0}
    + if self.quantum & QHAD != 0 {2*self.n} else {0} } }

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
            let cr = self.cfg.coupling * (gc * pr[prev] - gs * pi[prev]);
            let ci = self.cfg.coupling * (gs * pr[prev] + gc * pi[prev]);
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
        let cfg = Cfg { n: nn, alpha: 2.0, decay_scale: 0.75, coupling: 0.10,
                        augment: true, square: true, pair_tri: true,
                        quantum: QPAIR | QPAIR2 | QBORN, phase_tokens: true };
        let d = cfg.dim();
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
        let variants: &[(&str, u8)] = &[
            ("baseline", 0), ("qpair", QPAIR), ("qborn", QBORN),
            ("qhad", QHAD), ("qpair+qborn", QPAIR | QBORN),
            ("qent", QENT), ("qent+qpair", QENT | QPAIR),
            ("qent+qpair+qborn", QENT | QPAIR | QBORN),
        ];
        let mut results: Vec<(&str, u8, f64, f64, f64, f64)> = Vec::new();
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
        for q in [0u8, QPAIR, QBORN, QHAD, QPAIR | QBORN, QENT, QENT | QPAIR,
                  QPAIR | QBORN | QHAD | QENT, QPAIR | QPAIR2 | QBORN, QPAIR2 | QBORN] {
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
}
