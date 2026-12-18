//! Runtime probes of `cpu/CpuMatmul.java`: `int8Faster` (`backend.cpu.int8-activations=auto`) and `batchRows`
//! (`backend.cpu.batch-int8-rows=auto`).
//!
//! Both measure one model's weights once (cached per `ModelWeights`, like Java's `WeakHashMap`s) with the real matmul
//! kernels of this crate:
//!
//! * `int8_faster` times one token's single-token matmuls both ways — every quantized tensor of the first decoder layer
//!   weighted by the layer count, plus the LM head — keeping the faster path. On NEON dotprod the integer path wins by
//!   a wide margin.
//! * `batch_rows` finds the largest pass size in `{2, 3, 4, 6, 8, 12, 16}` for which running every token through the
//!   single-token int8 kernel (`mul_few`) is still faster than the float 4 x 4 tiles, by binary search: the per-row
//!   cost grows linearly with n, the tiles' cost much more slowly, so the two curves cross once.
//!
//! The probe shapes and rounds are Java's (best of 12 alternating single-token matmuls after 4 warm-up rounds; best of
//! 4 alternating multi-row matmuls after 2 warm-up rounds; the head timed over its first 2048 rows and scaled up).
//! See `rust/docs/07` / `docs/07-cpu-backend.md` §7.4.1 and §7.10.1.

use std::sync::{Arc, Mutex, Weak};
use std::time::Instant;

use jllm_formats::QTensor;
use jllm_model::model_weights::ModelWeights;
use jllm_model::weights::{AttnWeights, DecoderLayer, LayerWeights, MlaQuery, MlpWeights};

use crate::int8;
use crate::level::Level;
use crate::matmul::{BATCH_DEFAULT, CpuMatmul};
use crate::pool::ThreadPool;

/// The pass sizes tried by `auto`, ascending (Java `BATCH_CANDIDATES`); the last is the cap.
pub const BATCH_CANDIDATES: [usize; 7] = [2, 3, 4, 6, 8, 12, 16];

/// The quantized tensors of the first layer when it is a decoder layer, in declaration order (Java's `collect` on
/// `DecoderLayer`). Empty for other architectures, as in Java where `layer` is only filled for `DecoderLayer`.
pub fn first_layer_tensors(w: &ModelWeights) -> Vec<&QTensor> {
    let mut out = Vec::new();
    let Some(LayerWeights::Decoder(d)) = w.layers.first() else {
        return out;
    };
    collect_decoder(d, &mut out);
    out
}

fn collect_decoder<'a>(d: &'a DecoderLayer, out: &mut Vec<&'a QTensor>) {
    match &d.attn {
        AttnWeights::Gqa(g) => {
            out.push(&g.wq);
            out.push(&g.wk);
            if let Some(wv) = &g.wv {
                out.push(wv);
            }
        }
        AttnWeights::Mla(m) => collect_mla(m, out),
    }
    out.push(&d.wo);
    match &d.mlp {
        MlpWeights::Dense(w) => {
            out.push(&w.gate_up);
            out.push(&w.down);
        }
        MlpWeights::Moe(w) => {
            out.push(&w.exp_gate_up);
            out.push(&w.exp_down);
            if let Some(s) = &w.shared {
                out.push(&s.gate_up);
                out.push(&s.down);
            }
        }
    }
}

fn collect_mla<'a>(m: &'a jllm_model::weights::MlaWeights, out: &mut Vec<&'a QTensor>) {
    match &m.query {
        MlaQuery::Proj(w) => out.push(w),
        MlaQuery::Lora { a, b, .. } => {
            out.push(a);
            out.push(b);
        }
    }
    out.push(&m.kv_a);
    out.push(&m.k_pe);
    if let Some(b) = &m.kv_b {
        out.push(b);
    }
    if let Some(b) = &m.k_b {
        out.push(b);
    }
    if let Some(b) = &m.v_b {
        out.push(b);
    }
}

/// Deterministic pseudo-normal inputs in `[-1, 1]` (the probe compares timings; the distribution only has to be
/// representative, like Java's `new Random(1).nextGaussian()`).
fn probe_input(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let mut v = 0.0f32;
        for _ in 0..4 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            v += (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
        }
        out.push(v * 1.7);
    }
    out
}

/// Best of 12 alternating runs after 4 warm-up rounds of a single-token matmul of `t` each way, in ns.
fn time_one(i8: &mut CpuMatmul, f32m: &mut CpuMatmul, t: &QTensor) -> (f64, f64) {
    let cols = t.cols();
    let inp = probe_input(cols, 1);
    let mut out = vec![0f32; t.rows()];
    let (mut best8, mut bestf) = (f64::INFINITY, f64::INFINITY);
    for round in 0..16 {
        let a = Instant::now();
        i8.mul(t, &inp, &mut out, 1, false);
        let b = Instant::now();
        f32m.mul(t, &inp, &mut out, 1, false);
        let c = Instant::now();
        if round >= 4 {
            best8 = best8.min((b - a).as_nanos() as f64);
            bestf = bestf.min((c - b).as_nanos() as f64);
        }
    }
    (best8, bestf)
}

/// Best of 4 alternating runs after 2 warm-up rounds of an `n`-token matmul of the first `rows` rows of `t`:
/// per-row int8, float tiles, in ns (Java `timeRows`).
fn time_rows(i8: &mut CpuMatmul, f32m: &mut CpuMatmul, t: &QTensor, rows: usize, n: usize) -> (f64, f64) {
    let inp = probe_input(n * t.cols(), 1);
    let mut out = vec![0f32; n * t.rows()];
    let (mut best8, mut bestf) = (f64::INFINITY, f64::INFINITY);
    for round in 0..6 {
        let a = Instant::now();
        i8.mul_rows(t, rows, &inp, &mut out, n, false);
        let b = Instant::now();
        f32m.mul_rows(t, rows, &inp, &mut out, n, false);
        let c = Instant::now();
        if round >= 2 {
            best8 = best8.min((b - a).as_nanos() as f64);
            bestf = bestf.min((c - b).as_nanos() as f64);
        }
    }
    (best8, bestf)
}

static INT8_CACHE: Mutex<Vec<(usize, Weak<ModelWeights>, bool)>> = Mutex::new(Vec::new());
static BATCH_CACHE: Mutex<Vec<(usize, Weak<ModelWeights>, usize)>> = Mutex::new(Vec::new());

/// `backend.cpu.int8-activations=auto`: whether single-token matmuls run faster with int8 activations than with
/// float ones on this machine and these weights. Cached per weights; prints Java's one-line result.
pub fn int8_faster(weights: &Arc<ModelWeights>, threads: usize) -> bool {
    let key = Arc::as_ptr(weights) as usize;
    if let Ok(mut cache) = INT8_CACHE.lock() {
        cache.retain(|(_, w, _)| w.strong_count() > 0);
        for (p, w, v) in cache.iter() {
            if *p == key && w.upgrade().is_some() {
                return *v;
            }
        }
    }
    let v = compute_int8_faster(weights, threads);
    if let Ok(mut cache) = INT8_CACHE.lock() {
        cache.push((key, Arc::downgrade(weights), v));
    }
    v
}

fn compute_int8_faster(weights: &ModelWeights, threads: usize) -> bool {
    let layer = first_layer_tensors(weights);
    let layers = weights.layers.len();
    let pool = Arc::new(ThreadPool::new(threads.max(1)));
    let mut i8 = CpuMatmul::new(pool.clone(), true, false);
    let mut f32m = CpuMatmul::new(pool, false, false);
    let mut t8 = 0.0f64;
    let mut tf = 0.0f64;
    let mut any = false;
    for t in &layer {
        any |= i8.use_int8(t);
        let (a, b) = time_one(&mut i8, &mut f32m, t);
        t8 += layers as f64 * a;
        tf += layers as f64 * b;
    }
    any |= i8.use_int8(&weights.lm_head);
    let (a, b) = time_one(&mut i8, &mut f32m, &weights.lm_head);
    t8 += a;
    tf += b;
    let faster = if any { t8 < tf } else { false };
    if any {
        eprintln!(
            "int8 activations: auto -> {} (one token's matmuls: int8 {:.1} ms [{}], float {:.1} ms)",
            if faster { "on" } else { "off" },
            t8 / 1e6,
            Level::active().name(),
            tf / 1e6
        );
    }
    faster
}

/// `backend.cpu.batch-int8-rows=auto`: the largest pass size `n` in [`BATCH_CANDIDATES`] for which running every
/// token through the single-token int8 kernel is still faster than the float 4 x 4 tiles. Cached per weights; prints
/// Java's one-line result (`BATCH_DEFAULT` and no line when there are no int8-covered tensors in the first layer).
pub fn batch_rows(weights: &Arc<ModelWeights>, threads: usize) -> usize {
    let key = Arc::as_ptr(weights) as usize;
    if let Ok(mut cache) = BATCH_CACHE.lock() {
        cache.retain(|(_, w, _)| w.strong_count() > 0);
        for (p, w, v) in cache.iter() {
            if *p == key && w.upgrade().is_some() {
                return *v;
            }
        }
    }
    let v = compute_batch_rows(weights, threads);
    if let Ok(mut cache) = BATCH_CACHE.lock() {
        cache.push((key, Arc::downgrade(weights), v));
    }
    v
}

fn compute_batch_rows(weights: &ModelWeights, threads: usize) -> usize {
    let layer = first_layer_tensors(weights);
    if layer.is_empty() {
        return BATCH_DEFAULT;
    }
    let t0 = Instant::now();
    let pool = Arc::new(ThreadPool::new(threads.max(1)));
    let mut i8 = CpuMatmul::new(pool.clone(), true, false);
    i8.set_few_rows(BATCH_CANDIDATES[BATCH_CANDIDATES.len() - 1]);
    let mut f32m = CpuMatmul::new(pool, false, false);
    let level = Level::active();
    let used: Vec<&QTensor> = layer
        .iter()
        .copied()
        .filter(|t| i8.use_int8(t) && int8::has_kernel(level, t.qtype()))
        .collect();
    let head = &weights.lm_head;
    let head_ok = i8.use_int8(head) && int8::has_kernel(level, head.qtype());
    let head_rows = head.rows().min(2048);
    let mut best = BATCH_DEFAULT;
    if !used.is_empty() {
        for t in &used {
            time_rows(&mut i8, &mut f32m, t, t.rows(), 2);
        }
        if head_ok {
            time_rows(&mut i8, &mut f32m, head, head_rows, 2);
        }
        best = 1;
        let mut lo = 0usize;
        let mut hi = BATCH_CANDIDATES.len() - 1;
        let mut trail = String::new();
        while lo <= hi {
            let mid = (lo + hi) / 2;
            let n = BATCH_CANDIDATES[mid];
            let mut t8 = 0.0f64;
            let mut tf = 0.0f64;
            for t in &used {
                let (a, b) = time_rows(&mut i8, &mut f32m, t, t.rows(), n);
                t8 += weights.layers.len() as f64 * a;
                tf += weights.layers.len() as f64 * b;
            }
            if head_ok {
                let (a, b) = time_rows(&mut i8, &mut f32m, head, head_rows, n);
                t8 += head.rows() as f64 / head_rows as f64 * a;
                tf += head.rows() as f64 / head_rows as f64 * b;
            }
            if !trail.is_empty() {
                trail.push(' ');
            }
            trail.push_str(&format!("{}:{:.1}/{:.1}", n, t8 / 1e6, tf / 1e6));
            if t8 < tf {
                best = n;
                lo = mid + 1;
            } else if mid == 0 {
                break;
            } else {
                hi = mid - 1;
            }
        }
        eprintln!(
            "batch int8 rows: auto -> {} (one pass's matmuls, rows:int8/float ms: {}; probe {} ms)",
            best,
            trail,
            t0.elapsed().as_millis()
        );
    }
    best
}
