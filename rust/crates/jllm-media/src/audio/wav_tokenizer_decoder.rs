//! Port of `audio/WavTokenizerDecoder.java`: the WavTokenizer (large, 75 tokens per second, 24 kHz) decoder, the
//! vocoder of OuteTTS: a codebook of 4096 vectors of 512 numbers, a Vocos backbone and an inverse-STFT head.
//!
//! 1. codes to features: one 512-vector per 13.3 ms frame;
//! 2. `embed`: Conv1d 512 to 768, kernel 7;
//! 3. `pos_net`: two residual blocks (GroupNorm 32, swish, Conv1d k3, twice), one single-head self-attention over all
//!    frames with 1x1 convolutions for q, k, v and the output, two more residual blocks, a GroupNorm;
//! 4. a layer norm, then 12 ConvNeXt blocks (depthwise Conv1d k7, layer norm, 768 to 2304, GELU, 2304 to 768,
//!    layer scale gamma, residual), a final layer norm (the adaptive norms are fixed at bandwidth id 0, as in the GGUF);
//! 5. the head: Linear 768 to 1282 = 641 log-magnitudes and 641 phases per frame; the spectrum
//!    `exp(m) (cos p + i sin p)` goes through an inverse real FFT of 1280 points, a Hann window, overlap-add with hop
//!    320 and a division by the window's squared envelope (Vocos' "same" padding: 480 samples trimmed at both ends),
//!    giving 320 samples per frame.
//!
//! Weights are read from llama.cpp's `WavTokenizer-Large-75-F16.gguf` (the F16 weights are expanded to floats). Dense
//! products are [`super::dense::Mat`] (`gemm`), the FFT is [`super::Fft`] (`rustfft`).

#![forbid(unsafe_code)]
#![allow(clippy::needless_range_loop)]

use std::path::Path;
use std::sync::Mutex;

use jllm_base::{Error, Result};
use jllm_cpu::dense::matmul_f32;
use jllm_cpu::vector;
use jllm_cpu::ThreadPool;
use jllm_formats::codec::dequantize_row;
use jllm_formats::{GgmlType, GgufFile};

use super::dense::{Mat, gelu, layer_norm};
use super::fft::Fft;
use crate::javamath::io_err;

pub const SAMPLE_RATE: i32 = 24000;
pub const HOP: usize = 320;
const N_FFT: usize = 1280;
const BINS: usize = N_FFT / 2 + 1;
const DIM: usize = 768;
const FEATURES: usize = 512;
const FFN: usize = 2304;
const EPS: f32 = 1e-6;
const GROUPS: usize = 32;

struct PosRes {
    n1g: Vec<f32>,
    n1b: Vec<f32>,
    c1: Mat,
    n2g: Vec<f32>,
    n2b: Vec<f32>,
    c2: Mat,
}

struct ConvNext {
    dw: Vec<f32>,
    dw_bias: Vec<f32>,
    norm_g: Vec<f32>,
    norm_b: Vec<f32>,
    pw1: Mat,
    pw2: Mat,
    gamma: Vec<f32>,
}

/// The decoder over a WavTokenizer GGUF (`WavTokenizerDecoder`).
pub struct WavTokenizerDecoder {
    /// Kept open as in Java (the weights were copied to floats; the mapping stays until the decoder is dropped).
    _gguf: GgufFile,
    pool: ThreadPool,
    codebook: Vec<f32>, // [4096][512]
    embed: Mat,         // [768][512*7]
    pos_res: Vec<PosRes>,
    att_q: Mat,
    att_k: Mat,
    att_v: Mat,
    att_out: Mat,
    att_norm_g: Vec<f32>,
    att_norm_b: Vec<f32>,
    pos_norm_g: Vec<f32>,
    pos_norm_b: Vec<f32>,
    tok_norm_g: Vec<f32>,
    tok_norm_b: Vec<f32>,
    blocks: Vec<ConvNext>,
    out_norm_g: Vec<f32>,
    out_norm_b: Vec<f32>,
    head: Mat, // [1282][768]
    window: Vec<f32>,
    fft: Fft,
    lock: Mutex<()>,
    trace: Mutex<Option<Vec<Vec<f32>>>>,
}

fn floats(gguf: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let t = gguf.tensor(name)?;
    let data = gguf.data(t);
    let n = t.elements() as usize;
    let mut out = vec![0f32; n];
    match t.ggml_type {
        GgmlType::F16 | GgmlType::F32 => {
            dequantize_row(t.ggml_type, &data, n, &mut out)?;
        }
        other => {
            return Err(Error::invalid(format!("{name} has type {other}, expected F16 or F32")));
        }
    }
    Ok(out)
}

fn mat(gguf: &GgufFile, name: &str, rows: usize, cols: usize, bias: &str) -> Result<Mat> {
    Mat::new(floats(gguf, name)?, rows, cols, Some(floats(gguf, bias)?))
}

impl WavTokenizerDecoder {
    /// Opens a WavTokenizer GGUF (`architecture = wavtokenizer-dec`) and loads its weights as floats.
    pub fn new(gguf_path: &Path, threads: usize) -> Result<WavTokenizerDecoder> {
        let gguf = GgufFile::open(gguf_path)?;
        let pool = ThreadPool::new(threads);
        let arch = gguf.str("general.architecture", "").to_string();
        if arch != "wavtokenizer-dec" {
            let name = gguf_path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            return Err(io_err(format!("{name} is not a WavTokenizer decoder (architecture '{arch}')")));
        }
        let codebook = floats(&gguf, "token_embd.weight")?;
        let embed = mat(&gguf, "conv1d.weight", DIM, FEATURES * 7, "conv1d.bias")?;
        let mut pos_res = Vec::with_capacity(4);
        for i in 0..4 {
            let b = if i < 2 { i } else { i + 1 }; // posnet blocks 0, 1, 3, 4 are residual; 2 is attention; 5 the norm
            let p = format!("posnet.{b}.");
            pos_res.push(PosRes {
                n1g: floats(&gguf, &format!("{p}norm1.weight"))?,
                n1b: floats(&gguf, &format!("{p}norm1.bias"))?,
                c1: mat(&gguf, &format!("{p}conv1.weight"), DIM, DIM * 3, &format!("{p}conv1.bias"))?,
                n2g: floats(&gguf, &format!("{p}norm2.weight"))?,
                n2b: floats(&gguf, &format!("{p}norm2.bias"))?,
                c2: mat(&gguf, &format!("{p}conv2.weight"), DIM, DIM * 3, &format!("{p}conv2.bias"))?,
            });
        }
        let att_norm_g = floats(&gguf, "posnet.2.attn_norm.weight")?;
        let att_norm_b = floats(&gguf, "posnet.2.attn_norm.bias")?;
        let att_q = mat(&gguf, "posnet.2.attn_q.weight", DIM, DIM, "posnet.2.attn_q.bias")?;
        let att_k = mat(&gguf, "posnet.2.attn_k.weight", DIM, DIM, "posnet.2.attn_k.bias")?;
        let att_v = mat(&gguf, "posnet.2.attn_v.weight", DIM, DIM, "posnet.2.attn_v.bias")?;
        let att_out = mat(&gguf, "posnet.2.attn_output.weight", DIM, DIM, "posnet.2.attn_output.bias")?;
        let pos_norm_g = floats(&gguf, "posnet.5.attn_norm.weight")?;
        let pos_norm_b = floats(&gguf, "posnet.5.attn_norm.bias")?;
        let tok_norm_g = floats(&gguf, "token_embd_norm.weight")?;
        let tok_norm_b = floats(&gguf, "token_embd_norm.bias")?;
        let mut blocks = Vec::with_capacity(12);
        for i in 0..12 {
            let p = format!("convnext.{i}.");
            blocks.push(ConvNext {
                dw: floats(&gguf, &format!("{p}dw.weight"))?,
                dw_bias: floats(&gguf, &format!("{p}dw.bias"))?,
                norm_g: floats(&gguf, &format!("{p}norm.weight"))?,
                norm_b: floats(&gguf, &format!("{p}norm.bias"))?,
                pw1: mat(&gguf, &format!("{p}pw1.weight"), FFN, DIM, &format!("{p}pw1.bias"))?,
                pw2: mat(&gguf, &format!("{p}pw2.weight"), DIM, FFN, &format!("{p}pw2.bias"))?,
                gamma: floats(&gguf, &format!("{p}gamma.weight"))?,
            });
        }
        let out_norm_g = floats(&gguf, "output_norm.weight")?;
        let out_norm_b = floats(&gguf, "output_norm.bias")?;
        let head = mat(&gguf, "output.weight", N_FFT + 2, DIM, "output.bias")?;
        let mut window = vec![0f32; N_FFT];
        for i in 0..N_FFT {
            window[i] = (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / N_FFT as f64).cos()) as f32;
        }
        Ok(WavTokenizerDecoder {
            _gguf: gguf,
            pool,
            codebook,
            embed,
            pos_res,
            att_q,
            att_k,
            att_v,
            att_out,
            att_norm_g,
            att_norm_b,
            pos_norm_g,
            pos_norm_b,
            tok_norm_g,
            tok_norm_b,
            blocks,
            out_norm_g,
            out_norm_b,
            head,
            window,
            fft: Fft::new(N_FFT),
            lock: Mutex::new(()),
            trace: Mutex::new(None),
        })
    }

    /// The number of audio samples `frames` codec frames decode to.
    pub fn samples_for(frames: usize) -> usize {
        frames * HOP
    }

    /// Starts recording the activations after each backbone stage (the Java public `trace` list): `take_trace`
    /// returns them.
    pub fn enable_trace(&self) {
        *self.trace.lock().unwrap() = Some(Vec::new());
    }

    /// The recorded activations (`[frames][768]` after every stage), and stops recording.
    pub fn take_trace(&self) -> Option<Vec<Vec<f32>>> {
        self.trace.lock().unwrap().take()
    }

    fn record_trace(&self, h: &[f32]) {
        if let Some(list) = self.trace.lock().unwrap().as_mut() {
            list.push(h.to_vec());
        }
    }

    /// Decodes codes (0..4095 each; larger ones are clamped) into 24 kHz mono samples.
    pub fn decode(&self, codes: &[i32]) -> Vec<f32> {
        let _g = self.lock.lock().unwrap();
        self.run(codes)
    }

    /// The backbone's output `[frames][768]` for testing (before the head).
    pub fn backbone(&self, codes: &[i32]) -> Vec<f32> {
        let _g = self.lock.lock().unwrap();
        self.backbone_run(codes)
    }

    fn backbone_run(&self, codes: &[i32]) -> Vec<f32> {
        let t = codes.len();
        if t == 0 {
            return Vec::new();
        }
        let mut x = vec![0f32; t * FEATURES];
        for i in 0..t {
            let c = codes[i].clamp(0, 4095) as usize;
            x[i * FEATURES..(i + 1) * FEATURES].copy_from_slice(&self.codebook[c * FEATURES..(c + 1) * FEATURES]);
        }
        // embed: conv k7 pad 3
        let col = im2col(&x, t, FEATURES, 7, 3);
        let mut h = vec![0f32; t * DIM];
        self.embed.apply(&self.pool, &col, t, &mut h, false);
        self.record_trace(&h);
        // pos_net
        for i in 0..2 {
            h = self.res_block(&h, t, &self.pos_res[i]);
            self.record_trace(&h);
        }
        h = self.attention(&h, t);
        self.record_trace(&h);
        for i in 2..4 {
            h = self.res_block(&h, t, &self.pos_res[i]);
            self.record_trace(&h);
        }
        group_norm(&mut h, t, &self.pos_norm_g, &self.pos_norm_b);
        self.record_trace(&h);
        // adaptive layer norm (bandwidth id 0) in place
        layer_norm_in_place(&mut h, t, DIM, &self.tok_norm_g, &self.tok_norm_b);
        self.record_trace(&h);
        let mut ffn = vec![0f32; t * FFN];
        let mut y = vec![0f32; t * DIM];
        for b in &self.blocks {
            depthwise(&h, t, b, &mut y);
            layer_norm_in_place(&mut y, t, DIM, &b.norm_g, &b.norm_b);
            b.pw1.apply(&self.pool, &y, t, &mut ffn, false);
            gelu(&mut ffn);
            b.pw2.apply(&self.pool, &ffn, t, &mut y, false);
            for i in 0..t {
                for c in 0..DIM {
                    h[i * DIM + c] += b.gamma[c] * y[i * DIM + c];
                }
            }
            self.record_trace(&h);
        }
        layer_norm_in_place(&mut h, t, DIM, &self.out_norm_g, &self.out_norm_b);
        h
    }

    fn run(&self, codes: &[i32]) -> Vec<f32> {
        let t = codes.len();
        if t == 0 {
            return Vec::new();
        }
        let h = self.backbone_run(codes);
        let mut spec = vec![0f32; t * (N_FFT + 2)];
        self.head.apply(&self.pool, &h, t, &mut spec, false);
        self.istft(&spec, t)
    }

    fn res_block(&self, x: &[f32], t: usize, r: &PosRes) -> Vec<f32> {
        let mut a = x.to_vec();
        group_norm(&mut a, t, &r.n1g, &r.n1b);
        swish(&mut a);
        let col = im2col(&a, t, DIM, 3, 1);
        let mut b = vec![0f32; t * DIM];
        r.c1.apply(&self.pool, &col, t, &mut b, false);
        group_norm(&mut b, t, &r.n2g, &r.n2b);
        swish(&mut b);
        let col = im2col(&b, t, DIM, 3, 1);
        let mut out = x.to_vec();
        r.c2.apply(&self.pool, &col, t, &mut out, true);
        out
    }

    /// The posnet's self-attention: one head of width 768 over all frames, q k v and the output as 1x1 convolutions.
    fn attention(&self, x: &[f32], t: usize) -> Vec<f32> {
        let mut n = x.to_vec();
        group_norm(&mut n, t, &self.att_norm_g, &self.att_norm_b);
        let mut q = vec![0f32; t * DIM];
        let mut k = vec![0f32; t * DIM];
        let mut v = vec![0f32; t * DIM];
        self.att_q.apply(&self.pool, &n, t, &mut q, false);
        self.att_k.apply(&self.pool, &n, t, &mut k, false);
        self.att_v.apply(&self.pool, &n, t, &mut v, false);
        let mut vt = vec![0f32; t * DIM]; // [768][t]
        for i in 0..t {
            for c in 0..DIM {
                vt[c * t + i] = v[i * DIM + c];
            }
        }
        let scale = (1.0 / (DIM as f64).sqrt()) as f32;
        for value in q.iter_mut() {
            *value *= scale;
        }
        let mut ctx = vec![0f32; t * DIM];
        let blocks = t.div_ceil(32);
        for b in 0..blocks {
            let t0 = b * 32;
            let nq = (t - t0).min(32);
            let mut sc = vec![0f32; nq * t];
            matmul_f32(
                &self.pool,
                &k,
                t,
                DIM,
                &q[t0 * DIM..(t0 + nq) * DIM],
                nq,
                &mut sc,
                false,
            );
            for r in 0..nq {
                let row = &mut sc[r * t..(r + 1) * t];
                let mut max = f32::NEG_INFINITY;
                for j in 0..t {
                    max = max.max(row[j]);
                }
                let sum = vector::softmax_exp(row, max);
                let inv = 1f32 / sum;
                for value in row.iter_mut() {
                    *value *= inv;
                }
            }
            let mut block = vec![0f32; nq * DIM];
            matmul_f32(&self.pool, &vt, DIM, t, &sc, nq, &mut block, false);
            ctx[t0 * DIM..(t0 + nq) * DIM].copy_from_slice(&block);
        }
        let mut out = x.to_vec();
        self.att_out.apply(&self.pool, &ctx, t, &mut out, true);
        out
    }

    /// The head's `[t][1282]` (641 log-magnitudes, then 641 phases) to audio.
    fn istft(&self, spec: &[f32], t: usize) -> Vec<f32> {
        let pad = (N_FFT - HOP) / 2;
        let out_len = (t - 1) * HOP + N_FFT;
        let mut y = vec![0f32; out_len];
        let mut env = vec![0f32; out_len];
        let mut frames: Vec<Vec<f32>> = Vec::with_capacity(t);
        let mut xr = vec![0f64; N_FFT];
        let mut xi = vec![0f64; N_FFT];
        let mut yr = vec![0f64; N_FFT];
        let mut yi = vec![0f64; N_FFT];
        for f in 0..t {
            let base = f * (N_FFT + 2);
            for k in 0..BINS {
                let mag = (spec[base + k] as f64).exp().min(100.0);
                let p = f64::from(spec[base + BINS + k]);
                let re = mag * p.cos();
                let im = mag * p.sin();
                // an inverse real FFT ignores the imaginary part of DC and Nyquist
                let im = if k == 0 || k == BINS - 1 { 0.0 } else { im };
                xr[k] = re;
                xi[k] = -im; // forward FFT of the conjugate = conjugate of the inverse FFT
                if k > 0 && k < BINS - 1 {
                    xr[N_FFT - k] = re;
                    xi[N_FFT - k] = im;
                }
            }
            self.fft.forward(&xr, &xi, &mut yr, &mut yi);
            let mut fr = vec![0f32; N_FFT];
            for n in 0..N_FFT {
                fr[n] = (yr[n] / N_FFT as f64) as f32 * self.window[n];
            }
            frames.push(fr);
        }
        for f in 0..t {
            let fr = &frames[f];
            let o = f * HOP;
            for n in 0..N_FFT {
                y[o + n] += fr[n];
                env[o + n] += self.window[n] * self.window[n];
            }
        }
        let mut out = vec![0f32; out_len - 2 * pad];
        for i in 0..out.len() {
            out[i] = y[pad + i] / env[pad + i];
        }
        out
    }
}

/// `col[t][c * k + j] = x[t + j - pad][c]` (zero outside), for a convolution as a matrix product.
fn im2col(x: &[f32], t: usize, c: usize, k: usize, pad: usize) -> Vec<f32> {
    let mut col = vec![0f32; t * c * k];
    for i in 0..t {
        let base = i * c * k;
        for j in 0..k {
            let src = i as isize + j as isize - pad as isize;
            if src < 0 || src >= t as isize {
                continue;
            }
            let so = src as usize * c;
            for ch in 0..c {
                col[base + ch * k + j] = x[so + ch];
            }
        }
    }
    col
}

/// GroupNorm with 32 groups over `[t][768]` in place: statistics per group over its 24 channels and all frames.
fn group_norm(x: &mut [f32], t: usize, gamma: &[f32], beta: &[f32]) {
    let per = DIM / GROUPS;
    for g in 0..GROUPS {
        let mut sum = 0f64;
        for i in 0..t {
            let o = i * DIM + g * per;
            for c in 0..per {
                sum += f64::from(x[o + c]);
            }
        }
        let n = (t * per) as f64;
        let mean = sum / n;
        let mut var = 0f64;
        for i in 0..t {
            let o = i * DIM + g * per;
            for c in 0..per {
                let d = f64::from(x[o + c]) - mean;
                var += d * d;
            }
        }
        let inv = (1.0 / (var / n + f64::from(EPS)).sqrt()) as f32;
        let m = mean as f32;
        for i in 0..t {
            let o = i * DIM + g * per;
            for c in 0..per {
                let ch = g * per + c;
                x[o + c] = (x[o + c] - m) * inv * gamma[ch] + beta[ch];
            }
        }
    }
}

fn swish(a: &mut [f32]) {
    for v in a.iter_mut() {
        // x * sigmoid(x) = x / (1 + e^-x)
        *v = *v / (1.0 + vector::exp_fast(-*v));
    }
}

fn layer_norm_in_place(x: &mut [f32], n: usize, d: usize, gamma: &[f32], beta: &[f32]) {
    let src = x.to_vec();
    layer_norm(&src, n, d, gamma, Some(beta), EPS, x);
}

/// Depthwise Conv1d (kernel 7, pad 3) of `[t][768]` into `y`. The weights are `[768][7]`.
fn depthwise(h: &[f32], t: usize, b: &ConvNext, y: &mut [f32]) {
    for i in 0..t {
        for c in 0..DIM {
            let mut acc = b.dw_bias[c];
            for j in 0..7 {
                let src = i as isize + j as isize - 3;
                if src >= 0 && src < t as isize {
                    acc += b.dw[c * 7 + j] * h[src as usize * DIM + c];
                }
            }
            y[i * DIM + c] = acc;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_per_frame_is_320() {
        assert_eq!(WavTokenizerDecoder::samples_for(0), 0);
        assert_eq!(WavTokenizerDecoder::samples_for(75), 24000);
    }

    #[test]
    fn im2col_pads_the_edges() {
        let x = vec![1f32, 2.0, 3.0, 4.0]; // t=2, c=2
        let col = im2col(&x, 2, 2, 3, 1);
        // t=0: j=0 src=-1 zero; j=1 src=0 -> [1,2]; j=2 src=1 -> [3,4]
        assert_eq!(&col[0..6], &[0.0, 1.0, 3.0, 0.0, 2.0, 4.0]);
        // t=1: j=0 src=0 -> [1,2]; j=1 src=1 -> [3,4]; j=2 src=2 zero
        assert_eq!(&col[6..12], &[1.0, 3.0, 0.0, 2.0, 4.0, 0.0]);
    }
}
