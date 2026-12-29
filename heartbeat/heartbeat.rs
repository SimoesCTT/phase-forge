// Copyright © 2026 Americo Simoes (OLYSSIPO / SimoesCTT). All rights reserved.
// Phase Forge Source-Available Licence 1.0 — see LICENSE / COPYRIGHT.md. Not open source.
//! Phase Forge heartbeat: CPU-only phase AI learning on GitHub Actions.
//! Std-only Rust, compiled with plain rustc. Ingests a numeric stream
//! (Singapore hourly temperature from Open-Meteo, fetched free by the
//! workflow; committed seed CSV as fallback), runs a 64-phasor reservoir,
//! learns online with normalised LMS on the readout only, and persists
//! weights + counters back into the repo. The repo is its memory.
//! Honest limits: one-step prediction of a smooth weather series is an
//! easy task; this proves the living loop, not intelligence. Not an LLM.
use std::env;
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

const GAMMA: [f64; 64] = [
    14.1347251417, 21.0220396388, 25.0108575801, 30.4248761259,
    32.9350615877, 37.5861781588, 40.9187190121, 43.3270732809,
    48.0051508812, 49.7738324777, 52.9703214777, 56.4462476970,
    59.3470440026, 60.8317785246, 65.1125440481, 67.0798105295,
    69.5464017112, 72.0671576740, 75.7046906991, 77.1448400689,
    79.3373750202, 82.9103808541, 84.7354929805, 87.4252746131,
    88.8091112076, 92.4918992706, 94.6513440405, 95.8706342282,
    98.8311942182, 101.3178510057, 103.7255380405, 105.4466230523,
    107.1686111843, 111.0295355432, 111.8746591769, 114.3202209155,
    116.2266803213, 118.7907828659, 121.3701250026, 122.9468292939,
    124.2568185543, 127.5166838796, 129.5787041999, 131.0876885309,
    133.4977372026, 134.7565097536, 138.1160420545, 139.7362089522,
    141.1237074040, 143.1118458076, 146.0009824868, 147.4227653426,
    150.0535204207, 150.9252576122, 153.0246938112, 156.1129092942,
    157.5975918179, 158.8499881716, 161.1889641376, 163.0307096873,
    165.5370691870, 167.1844399782, 169.0945154375, 169.9119764796,
];

fn numbers_after(s: &str, key: &str) -> Vec<f64> {
    // tiny extractor for our own state file: numbers inside [ ] after key
    let Some(pos) = s.find(key) else { return Vec::new() };
    let rest = &s[pos + key.len()..];
    let Some(start) = rest.find('[') else { return Vec::new() };
    let Some(end) = rest.find(']') else { return Vec::new() };
    rest[start + 1..end]
        .split(',')
        .filter_map(|t| t.trim().parse::<f64>().ok())
        .collect()
}
fn int_after(s: &str, key: &str) -> u64 {
    let Some(pos) = s.find(key) else { return 0 };
    let rest = &s[pos + key.len()..];
    let digits: String = rest.chars().skip_while(|c| !c.is_ascii_digit())
        .take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().unwrap_or(0)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    // heartbeat <input.csv> <state.json> <bench.json> <history.csv> <source-label>
    let input = fs::read_to_string(&args[1]).expect("read input");
    let source = args.get(5).map(|s| s.as_str()).unwrap_or("unknown");
    let series: Vec<f64> = input.split(|c: char| c == ',' || c.is_whitespace())
        .filter_map(|t| t.trim().parse::<f64>().ok()).collect();
    assert!(series.len() > 50, "stream too short: {}", series.len());

    let mean = series.iter().sum::<f64>() / series.len() as f64;
    let sd = (series.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
        / series.len() as f64).sqrt().max(1e-9);
    let u: Vec<f64> = series.iter().map(|v| (v - mean) / sd).collect();

    // reservoir parameters, regenerable from the gamma table + fixed seed
    let (lo, hi) = (0.03f64.ln(), 1.4f64.ln());
    let (g0, g1) = (GAMMA[0], GAMMA[63]);
    let theta: Vec<f64> = GAMMA.iter()
        .map(|g| (lo + (g - g0) / (g1 - g0) * (hi - lo)).exp()).collect();
    let decay: Vec<f64> = theta.iter().map(|t| (1.0 - 0.25 * t).clamp(0.55, 0.995)).collect();
    let mut rng: u64 = 0x9E3779B97F4A7C15;
    let mut next = move || { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; rng };
    let gain: Vec<f64> = (0..64).map(|_| {
        let r = next();
        let sign = if r & 1 == 0 { -1.0 } else { 1.0 };
        sign * (0.5 + (r >> 11) as f64 / (1u64 << 53) as f64)
    }).collect();

    // load previous brain from the repo, if present
    let prev = fs::read_to_string(&args[2]).unwrap_or_default();
    let mut w = numbers_after(&prev, "\"weights\"");
    if w.len() != 129 { w = vec![0.0; 129]; }
    let runs = int_after(&prev, "\"runs\"") + 1;
    let steps_total = int_after(&prev, "\"steps_total\"") + (u.len() - 1) as u64;

    let (mut zr, mut zi) = (vec![0.0f64; 64], vec![0.0f64; 64]);
    let (mut se_first, mut se_second, mut se_persist, mut n_first, mut n_second) =
        (0.0, 0.0, 0.0, 0usize, 0usize);
    let half = u.len() / 2;
    for t in 0..u.len() - 1 {
        let (pr, pi) = (zr.clone(), zi.clone());
        for i in 0..64 {
            let prev_i = if i == 0 { 63 } else { i - 1 };
            let (ct, st) = (theta[i].cos(), theta[i].sin());
            let rr = decay[i] * (ct * pr[i] - st * pi[i]);
            let ri = decay[i] * (st * pr[i] + ct * pi[i]);
            // ring coupling, neighbour phase-shifted by golden angle
            let (gc, gs) = (0.73736887808f64, 0.67549029426f64);
            let cr = 0.12 * (gc * pr[prev_i] - gs * pi[prev_i]);
            let ci = 0.12 * (gs * pr[prev_i] + gc * pi[prev_i]);
            let mut a = rr + cr + gain[i] * u[t];
            let mut b = ri + ci;
            let s = 1.0 / (1.0 + (a * a + b * b) / 4.0).sqrt();
            a *= s; b *= s;
            zr[i] = a; zi[i] = b;
        }
        let mut f: Vec<f64> = Vec::with_capacity(129);
        f.extend_from_slice(&zr);
        f.extend_from_slice(&zi);
        f.push(1.0);
        let pred: f64 = w.iter().zip(&f).map(|(a, b)| a * b).sum();
        let err = u[t + 1] - pred;
        if t >= 24 { // washout
            if t < half { se_first += err * err; n_first += 1; }
            else { se_second += err * err; n_second += 1; }
            se_persist += (u[t + 1] - u[t]).powi(2);
        }
        // online learning: normalised LMS, readout only
        let norm: f64 = f.iter().map(|v| v * v).sum::<f64>() + 1.0;
        let lr = 0.5 / norm;
        for i in 0..129 { w[i] += lr * err * f[i]; }
    }
    let rmse_first = (se_first / n_first.max(1) as f64).sqrt() * sd;
    let rmse_second = (se_second / n_second.max(1) as f64).sqrt() * sd;
    let rmse_persist = (se_persist / (n_first + n_second).max(1) as f64).sqrt() * sd;
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();

    let weights: Vec<String> = w.iter().map(|v| format!("{v:.6}")).collect();
    let state = format!(
        "{{\n  \"runs\": {runs},\n  \"steps_total\": {steps_total},\n  \"updated_unix\": {now},\n  \"source\": \"{source}\",\n  \"stream_points\": {},\n  \"rmse_first_half_c\": {rmse_first:.4},\n  \"rmse_second_half_c\": {rmse_second:.4},\n  \"rmse_persistence_c\": {rmse_persist:.4},\n  \"note\": \"64 phasors, NLMS readout only, CPU. One-step weather prediction is easy; this proves the living loop, not intelligence.\",\n  \"weights\": [{}]\n}}\n",
        series.len(), weights.join(", "));
    fs::write(&args[2], &state).expect("write state");
    fs::write(&args[3], &state).expect("write bench copy for Pages");
    let mut hist = fs::read_to_string(&args[4]).unwrap_or_else(|_|
        "unix,runs,steps_total,points,rmse_first_c,rmse_second_c,rmse_persistence_c,source\n".into());
    hist.push_str(&format!("{now},{runs},{steps_total},{},{rmse_first:.4},{rmse_second:.4},{rmse_persist:.4},{source}\n",
        series.len()));
    fs::write(&args[4], hist).expect("write history");
    println!("heartbeat run {runs}: {} points, steps_total {steps_total}, \
        RMSE first {rmse_first:.4}C second {rmse_second:.4}C persistence {rmse_persist:.4}C",
        series.len());
}
