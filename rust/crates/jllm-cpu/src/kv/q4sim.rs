//! Port of `cpu/KvQ4Sim.java`: accuracy-study simulation of q4 KV variants (docs/07 §7.13, "where the error comes from";
//! never used unless `JLLM_Q4_SIM=true`, Java `-Dq4.sim=true`): K and V are rounded through the chosen quantizer and stored
//! dequantized in an f32 cache, so one run can vary what the shipped q4 cache fixes.
//!
//! The Java switches are JVM system properties (`q4.rotk`, `q4.rotv`, `q4.qk`, `q4.qv`, `q4.bits`, `q4.group`, `q4.symh`,
//! `q4.asymk`, `q4.asymv`, `q4.sink`, `q4.recent`); here they are the fields of [`Q4SimConfig`], read from the environment
//! by [`Q4SimConfig::from_env`] as `JLLM_Q4_ROTK` ... (same names, upper case) or set directly in a test.

use std::any::Any;
use std::sync::Mutex;

use super::attention::{AttnOpts, KvRows};
use super::cache::Flat;
use super::flat_f32::F32;
use super::kernels::SharedOut;
use super::Geom;
use crate::pool::ThreadPool;
use crate::vector;
use jllm_base::Result;
use jllm_formats::halves::{f16_to_f32, f32_to_f16};
use jllm_formats::javamath;
use jllm_kv::KvDtype;

/// The switches of the simulation (defaults: what the shipped q4 does, minus the recent window).
#[derive(Clone, Debug, PartialEq)]
pub struct Q4SimConfig {
    /// Normalized Hadamard rotation of K (`q4.rotk`, default on) and V (`q4.rotv`, default off).
    pub rot_k: bool,
    pub rot_v: bool,
    /// Min/max scale and offset instead of the symmetric levels, for K / V (`q4.asymk` / `q4.asymv`).
    pub asym_k: bool,
    pub asym_v: bool,
    /// A window of exact positions (`q4.recent`).
    pub recent: usize,
    /// Group size (`q4.group`, default 32) and bits (`q4.bits`, default 4).
    pub group: usize,
    pub bits: u32,
    /// Quantize K / V at all (`q4.qk` / `q4.qv`, default on).
    pub qk: bool,
    pub qv: bool,
    /// The first positions stay exact (`q4.sink`).
    pub sink: usize,
    /// The shipped symmetric mid-rise levels; off: ggml Q4_0's `d = m / -8` (`q4.symh`, default off).
    pub symh: bool,
}

impl Default for Q4SimConfig {
    fn default() -> Self {
        Q4SimConfig { rot_k: true, rot_v: false, asym_k: false, asym_v: false, recent: 0, group: 32, bits: 4, qk: true, qv: true, sink: 0, symh: false }
    }
}

impl Q4SimConfig {
    /// The defaults overridden by `JLLM_Q4_ROTK`, `JLLM_Q4_ROTV`, `JLLM_Q4_ASYMK`, `JLLM_Q4_ASYMV`, `JLLM_Q4_RECENT`,
    /// `JLLM_Q4_GROUP`, `JLLM_Q4_BITS`, `JLLM_Q4_QK`, `JLLM_Q4_QV`, `JLLM_Q4_SINK`, `JLLM_Q4_SYMH`.
    pub fn from_env() -> Self {
        fn b(name: &str, d: bool) -> bool {
            std::env::var(name).map(|v| v.eq_ignore_ascii_case("true")).unwrap_or(d)
        }
        fn n(name: &str, d: usize) -> usize {
            std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(d)
        }
        let d = Q4SimConfig::default();
        Q4SimConfig {
            rot_k: b("JLLM_Q4_ROTK", d.rot_k),
            rot_v: b("JLLM_Q4_ROTV", d.rot_v),
            asym_k: b("JLLM_Q4_ASYMK", d.asym_k),
            asym_v: b("JLLM_Q4_ASYMV", d.asym_v),
            recent: n("JLLM_Q4_RECENT", d.recent),
            group: n("JLLM_Q4_GROUP", d.group),
            bits: n("JLLM_Q4_BITS", d.bits as usize) as u32,
            qk: b("JLLM_Q4_QK", d.qk),
            qv: b("JLLM_Q4_QV", d.qv),
            sink: n("JLLM_Q4_SINK", d.sink),
            symh: b("JLLM_Q4_SYMH", d.symh),
        }
    }
}

#[derive(Clone)]
pub(crate) struct Q4Sim {
    g: Geom,
    cfg: Q4SimConfig,
    deq: F32,
    ex_k: Vec<Vec<f32>>,
    ex_v: Vec<Vec<f32>>,
}

impl Q4Sim {
    pub(crate) fn new(g: Geom, cfg: Q4SimConfig) -> Q4Sim {
        let ex = |on: bool| -> Vec<Vec<f32>> { if on { (0..g.layers).map(|_| vec![0f32; g.ctx * g.kv_dim]).collect() } else { Vec::new() } };
        eprintln!(
            "KvQ4Sim rotk={} rotv={} asymk={} asymv={} recent={} group={} bits={}",
            cfg.rot_k, cfg.rot_v, cfg.asym_k, cfg.asym_v, cfg.recent, cfg.group, cfg.bits
        );
        Q4Sim { g, deq: F32::new(g), ex_k: ex(cfg.recent > 0), ex_v: ex(cfg.recent > 0), cfg }
    }
}

/// In-place normalized fast Walsh-Hadamard transform of `x[o .. o + n)` in blocks of the largest power of two dividing `n`.
pub fn fwht(x: &mut [f32], o: usize, n: usize) {
    let b = n & n.wrapping_neg();
    let mut bo = o;
    while bo < o + n {
        let mut h = 1;
        while h < b {
            let mut i = 0;
            while i < b {
                for j in i..i + h {
                    let u = x[bo + j];
                    let w = x[bo + j + h];
                    x[bo + j] = u + w;
                    x[bo + j + h] = u - w;
                }
                i += 2 * h;
            }
            h <<= 1;
        }
        let s = (1.0 / (b as f64).sqrt()) as f32;
        for v in &mut x[bo..bo + b] {
            *v *= s;
        }
        bo += b;
    }
}

/// `float16ToFloat(floatToFloat16(x))`.
fn h(x: f32) -> f32 {
    f16_to_f32(f32_to_f16(x))
}

impl Q4SimConfig {
    /// Quantize-dequantize the groups of `x[o .. o + n)` in place.
    fn qdq(&self, x: &mut [f32], o: usize, n: usize, asym: bool) {
        let levels = ((1u32 << self.bits) - 1) as i32;
        let mut g = o;
        while g < o + n {
            let grp = &mut x[g..g + self.group];
            if asym {
                let mut lo = f32::INFINITY;
                let mut hi = f32::NEG_INFINITY;
                for &v in grp.iter() {
                    lo = javamath::min(lo, v);
                    hi = javamath::max(hi, v);
                }
                let d = h((hi - lo) / levels as f32);
                let m = h(lo);
                for v in grp.iter_mut() {
                    let q = if d == 0.0 { 0.0 } else { javamath::max(0.0, javamath::min(levels as f32, ((*v - m) / d).round_ties_even())) };
                    *v = q.mul_add(d, m);
                }
            } else if self.symh {
                let mut a = 0f32;
                for &v in grp.iter() {
                    a = javamath::max(a, v.abs());
                }
                let hh = levels as f32 / 2.0; // 7.5
                let d = h(a / hh);
                for v in grp.iter_mut() {
                    let q = if d == 0.0 { 0.0 } else { javamath::max(0.0, javamath::min(levels as f32, (*v / d + hh).round_ties_even())) };
                    *v = (q - hh) * d;
                }
            } else {
                let mut m = 0f32;
                for &v in grp.iter() {
                    if v.abs() > m.abs() {
                        m = v;
                    }
                }
                let half = (1i32 << (self.bits - 1)) as f32;
                let d = h(m / -half);
                for v in grp.iter_mut() {
                    let q = if d == 0.0 { 0.0 } else { javamath::max(-half, javamath::min(half - 1.0, (*v / d).round_ties_even())) };
                    *v = q * d;
                }
            }
            g += self.group;
        }
    }
}

/// `STATS`: `[k | v][0 rows, 1 sum max/rms, 2 max max/rms, 3 sum sq err, 4 sum sq]`.
pub static STATS: Mutex<[[f64; 5]; 2]> = Mutex::new([[0.0; 5]; 2]);

fn stat(kind: usize, before: &[f32], after: &[f32]) {
    let (mut ss, mut mx, mut err) = (0f64, 0f64, 0f64);
    for (&b, &a) in before.iter().zip(after) {
        ss += b as f64 * b as f64;
        mx = mx.max((b as f64).abs());
        err += (b as f64 - a as f64) * (b as f64 - a as f64);
    }
    let rms = (ss / before.len() as f64).sqrt();
    if rms == 0.0 {
        return;
    }
    let mut st = STATS.lock().unwrap_or_else(|e| e.into_inner());
    let st = &mut st[kind];
    st[0] += 1.0;
    st[1] += mx / rms;
    st[2] = st[2].max(mx / rms);
    st[3] += err;
    st[4] += ss;
}

/// The error statistics of the stores so far, as Java prints them.
pub fn stats() -> String {
    let st = STATS.lock().unwrap_or_else(|e| e.into_inner());
    let mut b = String::new();
    for k in 0..2 {
        let s = st[k];
        b.push_str(&format!(
            "{}: rows {:.0}, max/rms mean {:.2} max {:.2}, rel rms err {:.4}\n",
            if k == 0 { "K" } else { "V" },
            s[0],
            s[1] / s[0],
            s[2],
            (s[3] / s[4]).sqrt()
        ));
    }
    b
}

impl Flat for Q4Sim {
    fn store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32], n: usize) {
        let (hd, kvd, kvh) = (self.g.head_dim, self.g.kv_dim, self.g.kv_heads);
        let c = &self.cfg;
        let mut kq = k[..n * kvd].to_vec();
        let mut vq = v[..n * kvd].to_vec();
        for r in 0..n * kvh {
            let o = r * hd;
            if c.rot_k {
                fwht(&mut kq, o, hd);
            }
            if c.rot_v {
                fwht(&mut vq, o, hd);
            }
        }
        if c.recent > 0 {
            for i in 0..n * kvd {
                self.ex_k[layer][pos * kvd + i] = h(kq[i]);
                self.ex_v[layer][pos * kvd + i] = h(vq[i]);
            }
        }
        let k0 = kq.clone();
        let v0 = vq.clone();
        for r in 0..n * kvh {
            if pos + r / kvh < c.sink {
                continue; // an attention sink position stays exact
            }
            if c.qk {
                c.qdq(&mut kq, r * hd, hd, c.asym_k);
            }
            if c.qv {
                c.qdq(&mut vq, r * hd, hd, c.asym_v);
            }
            stat(0, &k0[r * hd..(r + 1) * hd], &kq[r * hd..(r + 1) * hd]);
            stat(1, &v0[r * hd..(r + 1) * hd], &vq[r * hd..(r + 1) * hd]);
        }
        self.deq.store(layer, pos, &kq, &vq, n);
    }

    fn attention(&mut self, pool: &ThreadPool, layer: usize, n: usize, pos: usize, q: &[f32], att: &mut [f32], o: &AttnOpts) {
        let (hd, qd) = (self.g.head_dim, self.g.q_dim);
        let mut qr = q[..n * qd].to_vec();
        if self.cfg.rot_k {
            for r in 0..n * qd / hd {
                fwht(&mut qr, r * hd, hd);
            }
        }
        if self.cfg.recent == 0 {
            self.deq.attention(pool, layer, n, pos, &qr, att, o);
        } else {
            self.simple(pool, layer, n, pos, &qr, att, o);
        }
        if self.cfg.rot_v {
            for r in 0..n * qd / hd {
                fwht(att, r * hd, hd);
            }
        }
    }

    fn stored_type(&self) -> KvDtype {
        KvDtype::F32
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn clone_box(&self) -> Box<dyn Flat> {
        Box::new(self.clone())
    }

    fn write_row(&self, layer: usize, values: bool, s: usize, out: &mut Vec<u8>) {
        self.deq.write_row(layer, values, s, out);
    }

    fn read_row(&mut self, layer: usize, values: bool, s: usize, inp: &mut &[u8]) {
        self.deq.read_row(layer, values, s, inp);
    }

    fn copy_layer(&mut self, _src: &dyn Flat, _layer: usize, _n: usize, _chunks_used: usize) -> Result<()> {
        Err(jllm_base::Error::Unsupported("the q4 simulation cache cannot be copied".into()))
    }
}

impl Q4Sim {
    /// The reference attention one (token, head) at a time, with the exact window.
    #[allow(clippy::too_many_arguments)]
    fn simple(&self, pool: &ThreadPool, layer: usize, n: usize, pos: usize, q: &[f32], att: &mut [f32], o: &AttnOpts) {
        let g = &self.g;
        let (hd, kvd) = (g.head_dim, g.kv_dim);
        let heads = g.q_dim / hd;
        let recent = self.cfg.recent;
        let out = SharedOut::new(att);
        pool.for_range(n * heads, 1, |i0, i1| {
            let mut kr = vec![0f32; hd];
            let mut sc = vec![0f32; pos + n];
            for i in i0..i1 {
                let t = i / heads;
                let hh = i % heads;
                let kg = hh / g.group;
                let p = pos + t;
                let len = p + 1;
                let first = if o.window > 0 { len.saturating_sub(o.window as usize) } else { 0 };
                let qo = t * g.q_dim + hh * hd;
                let mut max = f32::NEG_INFINITY;
                for s in first..len {
                    let mut d = if p - s < recent {
                        vector::dot(&q[qo..qo + hd], &self.ex_k[layer][s * kvd + kg * hd..s * kvd + (kg + 1) * hd])
                    } else {
                        KvRows::expand(&self.deq, layer, false, s, kg * hd, &mut kr);
                        vector::dot(&q[qo..qo + hd], &kr)
                    };
                    d *= o.scale;
                    if o.softcap > 0.0 {
                        d = (((d / o.softcap) as f64).tanh() as f32) * o.softcap;
                    }
                    sc[s] = d;
                    max = javamath::max(max, d);
                }
                let mut sum = 0f64;
                for s in first..len {
                    sc[s] = ((sc[s] - max) as f64).exp() as f32;
                    sum += sc[s] as f64;
                }
                // SAFETY: the (token, head) output row belongs to this task alone.
                let dst = unsafe { out.slice_mut(qo, hd) };
                dst.fill(0.0);
                for s in first..len {
                    let pr = (sc[s] as f64 / sum) as f32;
                    if p - s < recent {
                        vector::axpy(pr, &self.ex_v[layer][s * kvd + kg * hd..s * kvd + (kg + 1) * hd], dst);
                    } else {
                        KvRows::expand(&self.deq, layer, true, s, kg * hd, &mut kr);
                        vector::axpy(pr, &kr, dst);
                    }
                }
            }
        });
    }
}
