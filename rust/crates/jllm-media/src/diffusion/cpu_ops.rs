//! Port of `diffusion/CpuOps.java`: the float32 CPU implementation of [`Ops`], the correctness reference.
//!
//! Linear layers and convolutions are matrix products `C[M,N] = A[M,K] · W[K,N]`: a convolution gathers its input
//! patches (im2col) tile by tile (32 output rows, `MB` in Java) and both call the dense f32 product of
//! `jllm_cpu::dense` (the `gemm` crate, docs/30 §30.5, run inside the engine's [`ThreadPool`]). Java's packed panels
//! and 4×NR register tile disappear: `gemm` reads `W` `[N, K]` row-major directly. The arithmetic of the other ops is
//! the Java code line for line: double accumulations and float rounding where Java widens a `float` to `double`.

#![forbid(unsafe_code)]

use jllm_base::{Error, Result};
use jllm_cpu::ThreadPool;
use jllm_cpu::dense::matmul_f32;

use super::ops::{Act, Kind, Ops, Tensor};

/// `CpuOps.micro`'s block height: rows of the patch matrix gathered at a time.
const MB: usize = 32;

/// The CPU `Ops` (Java `CpuOps`).
pub struct CpuOps {
    pool: ThreadPool,
}

impl CpuOps {
    /// A CPU device using the machine's available parallelism (at least one thread).
    pub fn new() -> CpuOps {
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        CpuOps::with_threads(threads)
    }

    /// A CPU device with an explicit pool size (total threads including the caller).
    pub fn with_threads(threads: usize) -> CpuOps {
        CpuOps { pool: ThreadPool::new(threads.max(1)) }
    }

    /// Bytes of packed weights: zero here, because weights stay in their ordinary `[N, K]` layout.
    pub fn weight_bytes(&self) -> u64 {
        0
    }
}

impl Default for CpuOps {
    fn default() -> Self {
        CpuOps::new()
    }
}

/// `CpuOps.gelu`: the exact GELU `x · Φ(x)` with the rational `erf` below.
pub fn gelu(x: f32) -> f32 {
    0.5f32 * x * (1f32 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// `CpuOps.erf`: the rational approximation used by the GPU kernels too, argument clamped to [-4, 4].
pub fn erf(x: f32) -> f32 {
    const EA: [f32; 7] = [
        -2.72614225801306e-10,
        2.77068142495902e-08,
        -2.10102402082508e-06,
        -5.69250639462346e-05,
        -7.34990630326855e-04,
        -2.95459980854025e-03,
        -1.60960333262415e-02,
    ];
    const EB: [f32; 5] = [
        -1.45660718464996e-05,
        -2.13374055278905e-04,
        -1.68282697438203e-03,
        -7.37332916720468e-03,
        -1.42647390514189e-02,
    ];
    let c = crate::javamath::max_f32(-4f32, crate::javamath::min_f32(4f32, x));
    let x2 = c * c;
    let mut p = EA[0];
    for &a in &EA[1..] {
        p = p * x2 + a;
    }
    let mut q = EB[0];
    for &b in &EB[1..] {
        q = q * x2 + b;
    }
    c * p / q
}

/// `CpuOps.silu`: `x / (1 + exp(-x))`, the exponential in double as Java's `Math.exp` is.
pub fn silu(x: f32) -> f32 {
    x / (1f32 + (-f64::from(x)).exp() as f32)
}

/// `CpuOps.activate`.
pub fn activate(v: f32, act: Act) -> f32 {
    match act {
        Act::None => v,
        Act::Silu => silu(v),
        Act::Gelu => gelu(v),
        Act::QuickGelu => {
            let q = -1.702f32 * v;
            v / (1f32 + f64::from(q).exp() as f32)
        }
        Act::GeluTanh => {
            let v3 = v * v * v;
            let inner = 0.7978845608028654f32 * (v + 0.044715f32 * v3);
            0.5f32 * v * (1f32 + f64::from(inner).tanh() as f32)
        }
    }
}

fn check_vec(name: &str, t: &Tensor, len: usize) -> Result<()> {
    if t.numel() != len {
        return Err(Error::invalid(format!(
            "{name} has {} values, expected {len}",
            t.numel()
        )));
    }
    Ok(())
}

/// Applies the epilogue Java's `CpuOps.store` applies: bias, channel bias, activation, residual.
#[allow(clippy::too_many_arguments)]
fn epilogue(
    row: usize,
    col0: usize,
    nc: usize,
    raw: &[f32],
    out: &mut [f32],
    out_n: usize,
    bias: Option<&[f32]>,
    chan: Option<&[f32]>,
    chan_rows_per: usize,
    act: Act,
    residual: Option<&[f32]>,
) {
    let row_base = row * out_n + col0;
    for j in 0..nc {
        let mut v = raw[j];
        if let Some(b) = bias {
            v += b[col0 + j];
        }
        if let Some(c) = chan {
            let cb = (row / chan_rows_per) * out_n + col0;
            v += c[cb + j];
        }
        v = activate(v, act);
        if let Some(r) = residual {
            v += r[row_base + j];
        }
        out[row_base + j] = v;
    }
}

impl Ops for CpuOps {
    fn name(&self) -> &str {
        "cpu"
    }

    fn half(&self) -> bool {
        false
    }

    fn create(&self, shape: &[usize]) -> Result<Tensor> {
        Tensor::zeros(shape.to_vec())
    }

    fn upload(&self, data: Vec<f32>, shape: &[usize]) -> Result<Tensor> {
        Tensor::new(shape.to_vec(), data)
    }

    fn download(&self, t: &Tensor) -> Vec<f32> {
        t.data().to_vec()
    }

    fn vector(&self, data: Vec<f32>, shape: &[usize]) -> Result<Tensor> {
        Tensor::new(shape.to_vec(), data)
    }

    fn weight(&self, t: &jllm_formats::safetensors::Tensor, kind: Kind) -> Result<Tensor> {
        let src = t.to_float_vec()?;
        let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
        if kind == Kind::Vector {
            return Tensor::new(shape, src);
        }
        let n = *shape
            .first()
            .ok_or_else(|| Error::invalid("weight has no dimensions"))?;
        if kind == Kind::Conv {
            if shape.len() != 4 {
                return Err(Error::invalid(format!(
                    "conv weight must be 4-dimensional, got {shape:?}"
                )));
            }
            let (ci, kh, kw) = (shape[1], shape[2], shape[3]);
            let k = ci * kh * kw;
            let mut rows = vec![0f32; src.len()];
            for co in 0..n {
                for c in 0..ci {
                    for y in 0..kh {
                        for x in 0..kw {
                            rows[co * k + (y * kw + x) * ci + c] =
                                src[((co * ci + c) * kh + y) * kw + x];
                        }
                    }
                }
            }
            return Tensor::new(vec![n, kh, kw, ci], rows);
        }
        if n == 0 || !src.len().is_multiple_of(n) {
            return Err(Error::invalid(format!(
                "linear weight {shape:?} does not divide into rows"
            )));
        }
        let k = src.len() / n;
        Tensor::new(vec![n, k], src)
    }

    fn linear(
        &self,
        x: &Tensor,
        w: &Tensor,
        bias: Option<&Tensor>,
        residual: Option<&Tensor>,
        act: Act,
    ) -> Result<Tensor> {
        let rows = x.rows();
        if x.last() != w.dim(1) || w.rank() != 2 {
            return Err(Error::invalid(format!(
                "linear: input {}x{} does not fit weight {:?}",
                rows,
                x.last(),
                w.shape()
            )));
        }
        let (n, k) = (w.dim(0), w.dim(1));
        let mut shape = x.shape().to_vec();
        *shape.last_mut().unwrap() = n;
        let mut out = vec![0f32; rows * n];
        matmul_f32(&self.pool, w.data(), n, k, x.data(), rows, &mut out, false);
        if let Some(b) = bias {
            check_vec("bias", b, n)?;
        }
        if let Some(r) = residual {
            check_vec("residual", r, rows * n)?;
        }
        let b = bias.map(Tensor::data);
        let r = residual.map(Tensor::data);
        for row in 0..rows {
            let base = row * n;
            for j in 0..n {
                let mut v = out[base + j];
                if let Some(b) = b {
                    v += b[j];
                }
                v = activate(v, act);
                if let Some(r) = r {
                    v += r[base + j];
                }
                out[base + j] = v;
            }
        }
        Tensor::new(shape, out)
    }

    fn conv2d(
        &self,
        x: &Tensor,
        w: &Tensor,
        bias: Option<&Tensor>,
        stride: usize,
        pad_t: usize,
        pad_l: usize,
        pad_b: usize,
        pad_r: usize,
        chan_bias: Option<&Tensor>,
        residual: Option<&Tensor>,
    ) -> Result<Tensor> {
        if x.rank() != 4 || w.rank() != 4 {
            return Err(Error::invalid("conv2d expects [B,H,W,C] input and [Co,kh,kw,Ci] weight"));
        }
        let (b, h, wd, ci) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3));
        let (co, kh, kw, wci) = (w.dim(0), w.dim(1), w.dim(2), w.dim(3));
        if wci != ci {
            return Err(Error::invalid(format!(
                "conv2d: input {:?} does not fit weight {:?}",
                x.shape(),
                w.shape()
            )));
        }
        if stride == 0 {
            return Err(Error::invalid("conv2d: stride must be at least 1"));
        }
        if h + pad_t + pad_b < kh || wd + pad_l + pad_r < kw {
            return Err(Error::invalid(format!(
                "conv2d: padded input {}x{} is smaller than kernel {kh}x{kw}",
                h + pad_t + pad_b,
                wd + pad_l + pad_r
            )));
        }
        let ho = (h + pad_t + pad_b - kh) / stride + 1;
        let wo = (wd + pad_l + pad_r - kw) / stride + 1;
        let m = b * ho * wo;
        let k = w.dim(1) * w.dim(2) * w.dim(3);
        let out_shape = vec![b, ho, wo, co];
        let mut out = vec![0f32; m * co];
        if let Some(bb) = bias {
            check_vec("bias", bb, co)?;
        }
        if let Some(c) = chan_bias {
            check_vec("chanBias", c, b * co)?;
        }
        if let Some(r) = residual {
            check_vec("residual", r, m * co)?;
        }
        let bias_d = bias.map(Tensor::data);
        let chan_d = chan_bias.map(Tensor::data);
        let res_d = residual.map(Tensor::data);
        let chan_rows_per = ho * wo;
        let direct = kh == 1 && kw == 1 && stride == 1 && pad_t == 0 && pad_l == 0 && pad_b == 0 && pad_r == 0;
        if direct {
            let mut raw = vec![0f32; m * co];
            matmul_f32(&self.pool, w.data(), co, k, x.data(), m, &mut raw, false);
            for row in 0..m {
                epilogue(
                    row,
                    0,
                    co,
                    &raw[row * co..(row + 1) * co],
                    &mut out,
                    co,
                    bias_d,
                    chan_d,
                    chan_rows_per,
                    Act::None,
                    res_d,
                );
            }
            return Tensor::new(out_shape, out);
        }
        let xa = x.data();
        let hw = ho * wo;
        for m0 in (0..m).step_by(MB) {
            let m1 = (m0 + MB).min(m);
            let tm = m1 - m0;
            let mut a = vec![0f32; tm * k];
            for r in m0..m1 {
                let bi = r / hw;
                let rem = r % hw;
                let oy = rem / wo;
                let ox = rem % wo;
                let d = (r - m0) * k;
                let mut q = d;
                for ky in 0..kh {
                    let iy = oy as isize * stride as isize - pad_t as isize + ky as isize;
                    for kx in 0..kw {
                        let ix = ox as isize * stride as isize - pad_l as isize + kx as isize;
                        if iy < 0 || iy >= h as isize || ix < 0 || ix >= wd as isize {
                            for v in &mut a[q..q + ci] {
                                *v = 0f32;
                            }
                        } else {
                            let src = ((bi * h + iy as usize) * wd + ix as usize) * ci;
                            a[q..q + ci].copy_from_slice(&xa[src..src + ci]);
                        }
                        q += ci;
                    }
                }
            }
            let mut raw = vec![0f32; tm * co];
            matmul_f32(&self.pool, w.data(), co, k, &a, tm, &mut raw, false);
            for lr in 0..tm {
                let row = m0 + lr;
                epilogue(
                    row,
                    0,
                    co,
                    &raw[lr * co..(lr + 1) * co],
                    &mut out,
                    co,
                    bias_d,
                    chan_d,
                    chan_rows_per,
                    Act::None,
                    res_d,
                );
            }
        }
        Tensor::new(out_shape, out)
    }

    fn group_norm_samples(
        &self,
        x: &Tensor,
        gamma: &Tensor,
        beta: &Tensor,
        groups: usize,
        eps: f32,
        with_silu: bool,
        samples: usize,
    ) -> Result<Tensor> {
        let b = samples;
        let c = x.last();
        let rows = x.rows();
        if b == 0 || !rows.is_multiple_of(b) {
            return Err(Error::invalid(format!(
                "groupNormalization: {rows} rows are not divisible into {b} samples"
            )));
        }
        let hw = rows / b;
        if groups == 0 || !c.is_multiple_of(groups) {
            return Err(Error::invalid(format!(
                "groupNormalization: {c} channels are not divisible into {groups} groups"
            )));
        }
        let gs = c / groups;
        check_vec("gamma", gamma, c)?;
        check_vec("beta", beta, c)?;
        let g = gamma.data();
        let be = beta.data();
        let mut out = vec![0f32; x.numel()];
        let n = (hw * gs) as f64;
        for i in 0..b * groups {
            let bi = i / groups;
            let gi = i % groups;
            let c0 = gi * gs;
            let mut sum = 0f64;
            for p in 0..hw {
                let o = (bi * hw + p) * c + c0;
                for j in 0..gs {
                    sum += f64::from(x.data()[o + j]);
                }
            }
            let mean = (sum / n) as f32;
            let mut sq = 0f64;
            for p in 0..hw {
                let o = (bi * hw + p) * c + c0;
                for j in 0..gs {
                    let d = x.data()[o + j] - mean;
                    sq += f64::from(d) * f64::from(d);
                }
            }
            let rstd = (1.0 / (sq / n + f64::from(eps)).sqrt()) as f32;
            for p in 0..hw {
                let o = (bi * hw + p) * c + c0;
                for j in 0..gs {
                    let v = (x.data()[o + j] - mean) * rstd * g[c0 + j] + be[c0 + j];
                    out[o + j] = if with_silu { silu(v) } else { v };
                }
            }
        }
        Tensor::new(x.shape().to_vec(), out)
    }

    fn layer_norm(
        &self,
        x: &Tensor,
        gamma: Option<&Tensor>,
        beta: Option<&Tensor>,
        eps: f32,
    ) -> Result<Tensor> {
        let c = x.last();
        let rows = x.rows();
        if let Some(g) = gamma {
            check_vec("gamma", g, c)?;
        }
        if let Some(b) = beta {
            check_vec("beta", b, c)?;
        }
        let g = gamma.map(Tensor::data);
        let be = beta.map(Tensor::data);
        let mut out = vec![0f32; x.numel()];
        for r in 0..rows {
            let o = r * c;
            let mut s = 0f64;
            for j in 0..c {
                s += f64::from(x.data()[o + j]);
            }
            let mean = (s / c as f64) as f32;
            let mut q = 0f64;
            for j in 0..c {
                let d = x.data()[o + j] - mean;
                q += f64::from(d) * f64::from(d);
            }
            let rstd = (1.0 / (q / c as f64 + f64::from(eps)).sqrt()) as f32;
            for j in 0..c {
                let mut v = (x.data()[o + j] - mean) * rstd;
                if let Some(g) = g {
                    v *= g[j];
                }
                if let Some(be) = be {
                    v += be[j];
                }
                out[o + j] = v;
            }
        }
        Tensor::new(x.shape().to_vec(), out)
    }

    fn attention(&self, q: &Tensor, k: &Tensor, v: &Tensor, heads: usize, causal: bool) -> Result<Tensor> {
        if q.rank() < 2 || k.rank() < 2 || v.rank() < 2 {
            return Err(Error::invalid("attention expects [batch, length, features] tensors"));
        }
        let batch = q.dim(0);
        let lq = q.rows() / batch;
        let lk = k.rows() / batch;
        if k.dim(0) != batch || v.dim(0) != batch || v.rows() / batch != lk {
            return Err(Error::invalid(format!(
                "attention: q {:?}, k {:?}, v {:?} disagree",
                q.shape(),
                k.shape(),
                v.shape()
            )));
        }
        let dm = q.last();
        if k.last() != dm || v.last() != dm {
            return Err(Error::invalid("attention: feature widths differ"));
        }
        if heads == 0 || !dm.is_multiple_of(heads) {
            return Err(Error::invalid(format!(
                "attention: {dm} features are not divisible into {heads} heads"
            )));
        }
        let hd = dm / heads;
        let scale = (1.0 / (hd as f64).sqrt()) as f32;
        let mut out = vec![0f32; q.numel()];
        let qa = q.data();
        let ka = k.data();
        let va = v.data();
        let mut s = vec![0f32; lk];
        let dot = |a: &[f32], ao: usize, b: &[f32], bo: usize, n: usize| -> f32 {
            let mut acc = 0f32;
            for i in 0..n {
                acc += a[ao + i] * b[bo + i];
            }
            acc
        };
        for bi in 0..batch {
            for hi in 0..heads {
                for i in 0..lq {
                    let qo = (bi * lq + i) * dm + hi * hd;
                    let n = if causal { (i + 1).min(lk) } else { lk };
                    let mut mx = f32::NEG_INFINITY;
                    for j in 0..n {
                        let ko = (bi * lk + j) * dm + hi * hd;
                        let d = dot(qa, qo, ka, ko, hd) * scale;
                        s[j] = d;
                        mx = crate::javamath::max_f32(mx, d);
                    }
                    let mut sum = 0f32;
                    for j in 0..n {
                        let e = f64::from(s[j] - mx).exp() as f32;
                        s[j] = e;
                        sum += e;
                    }
                    let inv = 1f32 / sum;
                    let oo = qo;
                    for d in 0..hd {
                        out[oo + d] = 0f32;
                    }
                    for j in 0..n {
                        let p = s[j] * inv;
                        let vo = (bi * lk + j) * dm + hi * hd;
                        for d in 0..hd {
                            out[oo + d] += p * va[vo + d];
                        }
                    }
                }
            }
        }
        Tensor::new(q.shape().to_vec(), out)
    }

    fn geglu(&self, x: &Tensor) -> Result<Tensor> {
        let c2 = x.last();
        if !c2.is_multiple_of(2) {
            return Err(Error::invalid(format!("geglu: last dimension {c2} is odd")));
        }
        let n = c2 / 2;
        let rows = x.rows();
        let mut shape = x.shape().to_vec();
        *shape.last_mut().unwrap() = n;
        let mut out = vec![0f32; rows * n];
        for r in 0..rows {
            for j in 0..n {
                out[r * n + j] = x.data()[r * c2 + j] * gelu(x.data()[r * c2 + n + j]);
            }
        }
        Tensor::new(shape, out)
    }

    fn add(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        if a.shape() != b.shape() {
            return Err(Error::invalid(format!(
                "add: shapes {:?} and {:?} differ",
                a.shape(),
                b.shape()
            )));
        }
        let out: Vec<f32> = a.data().iter().zip(b.data()).map(|(&x, &y)| x + y).collect();
        Tensor::new(a.shape().to_vec(), out)
    }

    fn silu(&self, x: &Tensor) -> Result<Tensor> {
        let out = x.data().iter().map(|&v| silu(v)).collect();
        Tensor::new(x.shape().to_vec(), out)
    }

    fn upsample2x(&self, x: &Tensor) -> Result<Tensor> {
        if x.rank() != 4 {
            return Err(Error::invalid("upsample2x expects [B,H,W,C]"));
        }
        let (b, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3));
        let (h2, w2) = (h * 2, w * 2);
        let mut out = vec![0f32; b * h2 * w2 * c];
        for bi in 0..b {
            for oy in 0..h2 {
                let iy = oy / 2;
                for ox in 0..w2 {
                    let ix = ox / 2;
                    let src = ((bi * h + iy) * w + ix) * c;
                    let dst = ((bi * h2 + oy) * w2 + ox) * c;
                    out[dst..dst + c].copy_from_slice(&x.data()[src..src + c]);
                }
            }
        }
        Tensor::new(vec![b, h2, w2, c], out)
    }

    fn concat(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        let ca = a.last();
        let cb = b.last();
        let rows = a.rows();
        if rows != b.rows() {
            return Err(Error::invalid(format!(
                "concat: {} rows vs {} rows",
                rows,
                b.rows()
            )));
        }
        let mut shape = a.shape().to_vec();
        *shape.last_mut().unwrap() = ca + cb;
        let mut out = vec![0f32; rows * (ca + cb)];
        for r in 0..rows {
            let o = r * (ca + cb);
            out[o..o + ca].copy_from_slice(&a.data()[r * ca..(r + 1) * ca]);
            out[o + ca..o + ca + cb].copy_from_slice(&b.data()[r * cb..(r + 1) * cb]);
        }
        Tensor::new(shape, out)
    }

    fn swap_axes(&self, x: &Tensor, outer: usize, d1: usize, d2: usize, shape: &[usize]) -> Result<Tensor> {
        let c = x.last();
        let total = outer
            .checked_mul(d1)
            .and_then(|v| v.checked_mul(d2))
            .and_then(|v| v.checked_mul(c));
        if total != Some(x.numel()) {
            return Err(Error::invalid(format!(
                "swapAxes: {outer}x{d1}x{d2}x{c} does not fit {:?}",
                x.shape()
            )));
        }
        let out_shape = shape.to_vec();
        let out_n: usize = out_shape.iter().product();
        if out_n != x.numel() {
            return Err(Error::invalid(format!(
                "swapAxes: shape {out_shape:?} does not have {} elements",
                x.numel()
            )));
        }
        let mut out = vec![0f32; x.numel()];
        for o in 0..outer {
            for j2 in 0..d2 {
                for j1 in 0..d1 {
                    let src = ((o * d1 + j1) * d2 + j2) * c;
                    let dst = ((o * d2 + j2) * d1 + j1) * c;
                    out[dst..dst + c].copy_from_slice(&x.data()[src..src + c]);
                }
            }
        }
        Tensor::new(out_shape, out)
    }

    fn rms_norm(&self, x: &Tensor, gamma: Option<&Tensor>, eps: f32) -> Result<Tensor> {
        let c = x.last();
        if let Some(g) = gamma {
            check_vec("gamma", g, c)?;
        }
        let g = gamma.map(Tensor::data);
        let mut out = vec![0f32; x.numel()];
        for r in 0..x.rows() {
            let o = r * c;
            let mut q = 0f64;
            for j in 0..c {
                let v = x.data()[o + j];
                q += f64::from(v) * f64::from(v);
            }
            let rstd = (1.0 / (q / c as f64 + f64::from(eps)).sqrt()) as f32;
            for j in 0..c {
                let v = x.data()[o + j] * rstd;
                out[o + j] = g.map_or(v, |g| v * g[j]);
            }
        }
        Tensor::new(x.shape().to_vec(), out)
    }

    fn rope(&self, x: &Tensor, cos: &Tensor, sin: &Tensor, heads: usize, period: usize) -> Result<Tensor> {
        let dm = x.last();
        if heads == 0 || !dm.is_multiple_of(heads) {
            return Err(Error::invalid(format!(
                "rope: {dm} features are not divisible into {heads} heads"
            )));
        }
        let hd = dm / heads;
        if !hd.is_multiple_of(2) {
            return Err(Error::invalid(format!("rope: head width {hd} is odd")));
        }
        let half = hd / 2;
        let ct = cos.data();
        let st = sin.data();
        if ct.len() < period * half || st.len() < period * half {
            return Err(Error::invalid("rope: cos/sin tables are smaller than period x hd/2"));
        }
        let mut out = vec![0f32; x.numel()];
        for r in 0..x.rows() {
            let tr = (r % period) * half;
            for h in 0..heads {
                let o = r * dm + h * hd;
                for i in 0..half {
                    let c = ct[tr + i];
                    let s = st[tr + i];
                    let a = x.data()[o + 2 * i];
                    let b = x.data()[o + 2 * i + 1];
                    out[o + 2 * i] = c * a - s * b;
                    out[o + 2 * i + 1] = s * a + c * b;
                }
            }
        }
        Tensor::new(x.shape().to_vec(), out)
    }

    fn modulate(&self, x: &Tensor, tproj: &Tensor, table: &Tensor, spec: &[i32], batch: usize) -> Result<Tensor> {
        if spec.len() < 5 || batch == 0 {
            return Err(Error::invalid("modulate: spec needs 5 entries and batch > 0"));
        }
        let c = x.last();
        let per = x.rows() / batch;
        let tp = tproj.data();
        let tab = table.data();
        let mut out = vec![0f32; x.numel()];
        for r in 0..x.rows() {
            let b = (r / per) as isize;
            for j in 0..c {
                let sc_i = spec[3] as isize + j as isize;
                let sh_i = spec[4] as isize + j as isize;
                let ps = b * spec[0] as isize + spec[1] as isize + j as isize;
                let psh = b * spec[0] as isize + spec[2] as isize + j as isize;
                if sc_i < 0
                    || sh_i < 0
                    || ps < 0
                    || psh < 0
                    || sc_i as usize >= tab.len()
                    || sh_i as usize >= tab.len()
                    || ps as usize >= tp.len()
                    || psh as usize >= tp.len()
                {
                    return Err(Error::invalid("modulate: modulation index out of range"));
                }
                let sc = tab[sc_i as usize] + tp[ps as usize];
                let sh = tab[sh_i as usize] + tp[psh as usize];
                out[r * c + j] = x.data()[r * c + j] * (1f32 + sc) + sh;
            }
        }
        Tensor::new(x.shape().to_vec(), out)
    }

    fn gated_add(
        &self,
        res: &Tensor,
        y: &Tensor,
        tproj: &Tensor,
        table: &Tensor,
        tproj_stride: usize,
        tproj_offset: usize,
        table_offset: usize,
        batch: usize,
    ) -> Result<Tensor> {
        if batch == 0 || res.shape() != y.shape() {
            return Err(Error::invalid("gatedAdd: shapes differ or batch is zero"));
        }
        let c = res.last();
        let per = res.rows() / batch;
        let tp = tproj.data();
        let tab = table.data();
        let mut out = vec![0f32; res.numel()];
        for r in 0..res.rows() {
            let b = r / per;
            for j in 0..c {
                let ti = b * tproj_stride + tproj_offset + j;
                let tabi = table_offset + j;
                if ti >= tp.len() || tabi >= tab.len() {
                    return Err(Error::invalid("gatedAdd: modulation index out of range"));
                }
                let g = tab[tabi] + tp[ti];
                out[r * c + j] = res.data()[r * c + j] + y.data()[r * c + j] * g;
            }
        }
        Tensor::new(res.shape().to_vec(), out)
    }

    fn matrix(&self, data: Vec<f32>, kind: Kind, shape: &[usize]) -> Result<Tensor> {
        if kind == Kind::Vector {
            return Tensor::new(shape.to_vec(), data);
        }
        if shape.is_empty() || shape[0] == 0 {
            return Err(Error::invalid(format!("matrix: bad shape {shape:?}")));
        }
        Tensor::new(shape.to_vec(), data)
    }

    fn frame_shift(&self, x: &Tensor, shift: usize) -> Result<Tensor> {
        let t = x.dim(0);
        let per = x.numel() / t;
        let mut out = vec![0f32; x.numel()];
        for i in shift..t {
            let src = (i - shift) * per;
            let dst = i * per;
            out[dst..dst + per].copy_from_slice(&x.data()[src..src + per]);
        }
        Tensor::new(x.shape().to_vec(), out)
    }

    fn rows(&self, x: &Tensor, start: usize, count: usize) -> Result<Tensor> {
        let per = x.numel() / x.dim(0);
        if start.checked_add(count).is_none_or(|end| end > x.dim(0)) {
            return Err(Error::invalid(format!(
                "rows: {count} rows from {start} exceed {}",
                x.dim(0)
            )));
        }
        let mut shape = x.shape().to_vec();
        shape[0] = count;
        let mut out = vec![0f32; count * per];
        out.copy_from_slice(&x.data()[start * per..(start + count) * per]);
        Tensor::new(shape, out)
    }

    fn stack(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        if a.shape().len() < 2 || b.shape().len() < 2 || a.shape()[1..] != b.shape()[1..] {
            return Err(Error::invalid("stack: trailing dimensions differ"));
        }
        let mut shape = a.shape().to_vec();
        shape[0] = a.dim(0) + b.dim(0);
        let mut out = Vec::with_capacity(a.numel() + b.numel());
        out.extend_from_slice(a.data());
        out.extend_from_slice(b.data());
        Tensor::new(shape, out)
    }

    fn add_rows(&self, x: &Tensor, table: &Tensor, period: usize) -> Result<Tensor> {
        let c = x.last();
        if period == 0 || table.data().len() < period * c {
            return Err(Error::invalid("addRows: table is smaller than period x C"));
        }
        let t = table.data();
        let mut out = vec![0f32; x.numel()];
        for r in 0..x.rows() {
            let to = (r % period) * c;
            for j in 0..c {
                out[r * c + j] = x.data()[r * c + j] + t[to + j];
            }
        }
        Tensor::new(x.shape().to_vec(), out)
    }
}
