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
pub struct Cfg { pub n: usize, pub alpha: f64, pub decay_scale: f64, pub coupling: f64, pub augment: bool }

pub struct Bridge {
    pub cfg: Cfg,
    cos_t: Vec<f64>, sin_t: Vec<f64>, decay: Vec<f64>,
    code_r: Vec<Vec<f64>>, code_i: Vec<Vec<f64>>, // [sym][osc]
    zr: Vec<f64>, zi: Vec<f64>,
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
            code_r, code_i, zr: vec![0.0; cfg.n], zi: vec![0.0; cfg.n] }
    }
    pub fn reset(&mut self) { self.zr.iter_mut().for_each(|x| *x = 0.0); self.zi.iter_mut().for_each(|x| *x = 0.0); }
    /// Symbol -> phases: inject the symbol's phasor pattern, advance.
    pub fn step(&mut self, sym: usize) -> Vec<f64> {
        let (pr, pi) = (self.zr.clone(), self.zi.clone());
        let (gc, gs) = (0.73736887808f64, 0.67549029426f64); // golden angle
        for i in 0..self.cfg.n {
            let prev = if i == 0 { self.cfg.n - 1 } else { i - 1 };
            let rr = self.decay[i] * (self.cos_t[i] * pr[i] - self.sin_t[i] * pi[i]);
            let ri = self.decay[i] * (self.sin_t[i] * pr[i] + self.cos_t[i] * pi[i]);
            let cr = self.cfg.coupling * (gc * pr[prev] - gs * pi[prev]);
            let ci = self.cfg.coupling * (gs * pr[prev] + gc * pi[prev]);
            let mut zr = rr + cr + self.cfg.alpha * self.code_r[sym][i];
            let mut zi = ri + ci + self.cfg.alpha * self.code_i[sym][i];
            let s = 1.0 / (1.0 + (zr * zr + zi * zi) / 4.0).sqrt();
            zr *= s; zi *= s;
            self.zr[i] = zr; self.zi[i] = zi;
        }
        let mut f = Vec::with_capacity(2 * self.cfg.n + 1);
        f.extend_from_slice(&self.zr); f.extend_from_slice(&self.zi);
        if self.cfg.augment { // current symbol's own phasor pattern, direct to readout
            f.extend_from_slice(&self.code_r[sym]); f.extend_from_slice(&self.code_i[sym]);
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
    pub val_f: Vec<Vec<f64>>, pub val_t: Vec<usize>,
    pub test_f: Vec<Vec<f64>>, pub test_t: Vec<usize>,
}

/// Stream corpus once: accumulate train normal equations, store val/test
/// features. Splits are contiguous; state flows across boundaries.
pub fn collect(cfg: Cfg, ids: &[usize], train_end: usize, val_end: usize, train_cap: usize) -> Collected {
    let d = if cfg.augment { 4 * cfg.n + 1 } else { 2 * cfg.n + 1 }; let a = n_sym();
    let mut xtx = vec![vec![0.0; d]; d];
    let mut xty = vec![vec![0.0; a]; d];
    let (mut val_f, mut val_t, mut test_f, mut test_t) = (vec![], vec![], vec![], vec![]);
    let mut br = Bridge::new(cfg);
    let mut trained = 0usize;
    for t in 0..ids.len() - 1 {
        let f = br.step(ids[t]);
        let target = ids[t + 1];
        if t < 200 { continue; } // washout
        if t < train_end {
            if trained >= train_cap { continue; }
            trained += 1;
            for i in 0..d {
                xty[i][target] += f[i];
                let fi = f[i];
                for j in i..d { xtx[i][j] += fi * f[j]; }
            }
        } else if t < val_end { val_f.push(f); val_t.push(target); }
        else { test_f.push(f); test_t.push(target); }
    }
    for i in 0..d { for j in 0..i { xtx[i][j] = xtx[j][i]; } }
    Collected { xtx, xty, val_f, val_t, test_f, test_t }
}

pub fn accuracy(ro: &Readout, feats: &[Vec<f64>], targets: &[usize]) -> (f64, f64) {
    let (mut top1, mut top5) = (0usize, 0usize);
    for (f, &t) in feats.iter().zip(targets) {
        let s = ro.scores(f);
        let mut idx: Vec<usize> = (0..s.len()).collect();
        idx.sort_by(|&x, &y| s[y].partial_cmp(&s[x]).unwrap());
        if idx[0] == t { top1 += 1; }
        if idx[..5].contains(&t) { top5 += 1; }
    }
    (top1 as f64 / targets.len() as f64, top5 as f64 / targets.len() as f64)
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

    // Baselines first — the bar to beat.
    for order in [0usize, 1, 2, 3, 4] {
        println!("{}-gram test top1 {:.4}", order + 1,
            ngram_accuracy(&ids, order, train_end, val_end));
    }

    // Config sweep on validation; test touched once for the winner.
    let mut best: Option<(f64, Cfg, f64, Collected)> = None;
    for &(nn, alpha, decay_scale, augment) in &[
        (64usize, 0.9f64, 0.35f64, false), (128, 0.9, 0.35, false),
        (128, 1.4, 0.35, false), (128, 0.9, 0.55, false), (128, 1.4, 0.55, false),
        (128, 1.4, 0.55, true), (128, 2.0, 0.55, true), (128, 1.4, 0.75, true), (128, 2.0, 0.75, true),
    ] {
        {
            {
                let cfg = Cfg { n: nn, alpha, decay_scale, coupling: 0.10, augment };
                let col = collect(cfg, &ids, train_end, val_end, 55_000);
                let mut cfg_best = (0.0f64, 3.0f64);
                for &lambda in &[0.3f64, 3.0, 30.0] {
                    let ro = Readout::fit(&col.xtx, &col.xty, lambda);
                    let (v1, v5) = accuracy(&ro, &col.val_f, &col.val_t);
                    println!("n={} alpha={} decay={} aug={} lambda={} val top1 {:.4} top5 {:.4}",
                        nn, alpha, decay_scale, augment, lambda, v1, v5);
                    if v1 > cfg_best.0 { cfg_best = (v1, lambda); }
                }
                if best.as_ref().map_or(true, |(b, ..)| cfg_best.0 > *b) {
                    best = Some((cfg_best.0, cfg, cfg_best.1, col));
                }
            }
        }
    }
    let (v1, cfg, lambda, col) = best.unwrap();
    let ro = Readout::fit(&col.xtx, &col.xty, lambda);
    let (t1, t5) = accuracy(&ro, &col.test_f, &col.test_t);
    println!("\nWINNER n={} alpha={} decay={} aug={} lambda={} val {:.4} TEST top1 {:.4} top5 {:.4}",
        cfg.n, cfg.alpha, cfg.decay_scale, cfg.augment, lambda, v1, t1, t5);

    // Phase-decode check: scores -> phasor pattern -> nearest symbol.
    let br = Bridge::new(cfg);
    let (mut agree, mut phase_hit) = (0usize, 0usize);
    for (f, &t) in col.test_f.iter().zip(&col.test_t) {
        let s = ro.scores(f);
        let argmax = (0..s.len()).max_by(|&x, &y| s[x].partial_cmp(&s[y]).unwrap()).unwrap();
        let (pr, pi) = br.pattern_from_scores(&s);
        let dec = br.decode_pattern(&pr, &pi);
        if dec == argmax { agree += 1; }
        if dec == t { phase_hit += 1; }
    }
    println!("phase-pattern decode: agrees with argmax {:.4}, test top1 {:.4}",
        agree as f64 / col.test_t.len() as f64, phase_hit as f64 / col.test_t.len() as f64);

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
    let full = collect(cfg, &ids, n, n, 90_000);
    let ro_full = Readout::fit(&full.xtx, &full.xty, lambda);
    let scale = ro_full.w.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs())) / 127.0;
    let bytes: Vec<u8> = ro_full.w.iter().flatten()
        .map(|v| ((v / scale).round().clamp(-127.0, 127.0) as i8) as u8).collect();
    let json = format!(
        "{{\"alphabet\":{:?},\"n\":{},\"alpha\":{},\"decay_scale\":{},\"coupling\":{},\"augment\":{},\"scale\":{},\"weights_b64\":\"{}\",\"test_top1\":{:.4},\"test_top5\":{:.4}}}",
        ALPHABET, cfg.n, cfg.alpha, cfg.decay_scale, cfg.coupling, cfg.augment, scale, b64(&bytes), t1, t5);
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
        let br = Bridge::new(Cfg { n: 64, alpha: 0.7, decay_scale: 0.2, coupling: 0.1, augment: false });
        for s in 0..n_sym() {
            assert_eq!(br.decode_pattern(&br.code_r[s], &br.code_i[s]), s);
        }
    }
    #[test]
    fn codebook_patterns_are_distinct() {
        // Cross-correlation well below self-correlation (= n).
        let br = Bridge::new(Cfg { n: 64, alpha: 0.7, decay_scale: 0.2, coupling: 0.1, augment: false });
        for a in 0..n_sym() { for b in 0..n_sym() { if a != b {
            let mut acc = 0.0;
            for i in 0..64 { acc += br.code_r[a][i] * br.code_r[b][i] + br.code_i[a][i] * br.code_i[b][i]; }
            assert!(acc.abs() < 32.0, "symbols {} {} too similar: {}", a, b, acc);
        } } }
    }
    #[test]
    fn context_changes_state() {
        // Same last symbol, different history -> different phase state.
        let cfg = Cfg { n: 64, alpha: 0.7, decay_scale: 0.2, coupling: 0.1, augment: false };
        let mut b1 = Bridge::new(cfg); let mut b2 = Bridge::new(cfg);
        let mut f1 = vec![]; let mut f2 = vec![];
        for c in "the cat sat".chars() { f1 = b1.step(sym_id(c)); }
        for c in "a dog ran!!".chars() { f2 = b2.step(sym_id(c)); }
        let dist: f64 = f1.iter().zip(&f2).map(|(x, y)| (x - y).powi(2)).sum::<f64>().sqrt();
        assert!(dist > 0.5);
    }
    #[test]
    fn learns_a_pattern() {
        // Train on a repeating pattern; next-char accuracy must be high.
        let text: String = "phase forge learns ".repeat(400);
        let ids: Vec<usize> = text.chars().map(sym_id).collect();
        let cfg = Cfg { n: 64, alpha: 0.7, decay_scale: 0.2, coupling: 0.1, augment: false };
        let col = collect(cfg, &ids, ids.len() * 70 / 100, ids.len() * 82 / 100, 55_000);
        let ro = Readout::fit(&col.xtx, &col.xty, 3.0);
        let (t1, _) = accuracy(&ro, &col.test_f, &col.test_t);
        assert!(t1 > 0.85, "pattern accuracy {}", t1);
    }
}
