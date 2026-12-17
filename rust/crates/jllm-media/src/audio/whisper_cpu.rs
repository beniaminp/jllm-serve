//! Port of `audio/WhisperCpu.java`: Whisper on the CPU.
//!
//! Every dense layer is [`Mat::apply`] (the `gemm` product of `jllm_cpu::dense`, then bias and residual). The encoder's
//! convolutions are an im2col followed by the same product. Attention is two dot-product passes per head and block of
//! [`QBLOCK`] queries (`S = Q K^T`, the vectorised softmax, `O = P V` with V stored transposed so that both are rows of
//! the 8-lane `vector::dot`), and the (head, block) pairs are the tasks of the engine's [`ThreadPool`]. Java's version
//! of the same loops is in `WhisperCpu.java`; rules: [AGENTS.md](../../../AGENTS.md); chapter `rust/docs/15-whisper.md`.
//!
//! `gemm` must not run inside a pool task (it runs its own `for_range` on the pool, which would deadlock), so the
//! attention tasks use the row dots of `jllm_cpu::vector` and the products run between the tasks, as in Java.

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use jllm_base::{Error, Result};
use jllm_cpu::{ThreadPool, vector};

use super::dense::{add_in_place, gelu, layer_norm, scale_in_place};
use super::whisper_config::WhisperConfig;
use super::whisper_net::{WhisperNet, WhisperSession};
use super::whisper_weights::{Attn, WhisperWeights};

/// `LayerNorm` epsilon of the released checkpoints.
const LN_EPS: f32 = 1e-5;
/// Queries per attention task: the score block `[QBLOCK][len]` stays in cache.
const QBLOCK: usize = 32;

/// The mel input must be `n_mels x window_frames` (`WhisperCpu.encoder`'s check, an argument error).
fn check_mel(c: &WhisperConfig, mel: &[Vec<f32>]) -> Result<()> {
    let (nm, frames) = (c.n_mels, c.window_frames());
    if mel.len() != nm || mel.iter().any(|r| r.len() != frames) {
        return Err(Error::invalid(format!(
            "mel must be {nm} x {frames}, got {} x {}",
            mel.len(),
            mel.first().map_or(0, |r| r.len())
        )));
    }
    Ok(())
}

/// Whisper on the CPU: the weights and the thread pool.
pub struct WhisperCpu {
    w: Arc<WhisperWeights>,
    pool: ThreadPool,
}

impl WhisperCpu {
    /// `new WhisperCpu(w, threads)`: `threads` counts the caller too (see [`ThreadPool::new`]).
    pub fn new(w: WhisperWeights, threads: usize) -> WhisperCpu {
        WhisperCpu::from_shared(Arc::new(w), threads)
    }

    /// As [`new`](Self::new), with the weights shared with the caller (and with a Metal net built on the same
    /// checkpoint): Java keeps one `WhisperWeights` for the model and both nets.
    pub fn from_shared(w: Arc<WhisperWeights>, threads: usize) -> WhisperCpu {
        WhisperCpu {
            w,
            pool: ThreadPool::new(threads),
        }
    }

    pub fn weights(&self) -> &WhisperWeights {
        &self.w
    }

    /// Java `WhisperCpu.sessionOf`: a decoder session on an encoder output computed elsewhere, with the cross-attention
    /// keys and values computed on the GPU (each layer `[head][pos][hd]` keys, `[head][hd][pos]` values transposed).
    /// With `cross_k` and `cross_vt` both `None` the cross-attention projections are computed from the weights, as in
    /// Java's one-argument `CpuSession(enc)`. Only the Metal encoder (work package A6) makes such sessions.
    pub fn session_of<'a>(
        &'a self,
        encoder_output: &[f32],
        cross_k: Option<&[Vec<f32>]>,
        cross_vt: Option<&[Vec<f32>]>,
    ) -> Result<Box<dyn WhisperSession + 'a>> {
        let c = &self.w.cfg;
        let want = c.source_pos * c.d_model;
        if encoder_output.len() != want {
            return Err(Error::invalid(format!(
                "encoder output has {} values, expected {want}",
                encoder_output.len()
            )));
        }
        let enc = encoder_output.to_vec();
        let session = match (cross_k, cross_vt) {
            (None, None) => CpuSession::new(self, enc),
            (Some(k), Some(vt)) => {
                if k.len() != c.dec_layers || vt.len() != c.dec_layers {
                    return Err(Error::invalid(format!(
                        "cross-attention keys / values have {} / {} layers, expected {}",
                        k.len(),
                        vt.len(),
                        c.dec_layers
                    )));
                }
                for (layer, (kk, vv)) in k.iter().zip(vt).enumerate() {
                    if kk.len() != want || vv.len() != want {
                        return Err(Error::invalid(format!(
                            "cross-attention layer {layer} has {} / {} values, expected {want}",
                            kk.len(),
                            vv.len()
                        )));
                    }
                }
                CpuSession::with_cross(self, enc, k, vt)
            }
            _ => {
                return Err(Error::invalid(
                    "cross-attention keys and values must be given together",
                ));
            }
        };
        Ok(Box::new(session))
    }

    /// The encoder over one window: `[source_pos][d_model]` after the final layer norm.
    fn encoder(&self, mel: &[Vec<f32>]) -> Result<Vec<f32>> {
        let w = &self.w;
        let c = &w.cfg;
        let pool = &self.pool;
        let (d, nm, frames, t2) = (c.d_model, c.n_mels, c.window_frames(), c.source_pos);
        check_mel(c, mel)?;

        // conv1 (kernel 3, pad 1) as im2col + product: X[t][ch * 3 + k] = mel[ch][t + k - 1]
        let mut x1 = vec![0f32; frames * nm * 3];
        for t in 0..frames {
            for ch in 0..nm {
                for k in 0..3 {
                    let i = t as isize + k as isize - 1;
                    if (0..frames as isize).contains(&i) {
                        x1[t * nm * 3 + ch * 3 + k] = mel[ch][i as usize];
                    }
                }
            }
        }
        let mut h1 = vec![0f32; frames * d];
        w.conv1.apply(pool, &x1, frames, &mut h1, false);
        gelu(&mut h1);

        // conv2 (kernel 3, stride 2, pad 1): X[t][ch * 3 + k] = h1[2t + k - 1][ch]
        let mut x2 = vec![0f32; t2 * d * 3];
        for t in 0..t2 {
            for k in 0..3 {
                let i = 2 * t as isize + k as isize - 1;
                if (0..frames as isize).contains(&i) {
                    let src = i as usize * d;
                    for ch in 0..d {
                        x2[t * d * 3 + ch * 3 + k] = h1[src + ch];
                    }
                }
            }
        }
        let mut x = vec![0f32; t2 * d];
        w.conv2.apply(pool, &x2, t2, &mut x, false);
        gelu(&mut x);
        add_in_place(&mut x, &w.enc_pos[..t2 * d]);

        let heads = c.enc_heads;
        let hd = c.enc_head_dim();
        let ffn = c.enc_ffn;
        let scale = (1.0 / (hd as f64).sqrt()) as f32;
        let mut xn = vec![0f32; t2 * d];
        let mut q = vec![0f32; t2 * d];
        let mut k = vec![0f32; t2 * d];
        let mut v = vec![0f32; t2 * d];
        let mut hid = vec![0f32; t2 * ffn];
        for l in &w.enc {
            layer_norm(
                &x,
                t2,
                d,
                &l.self_attn.ln_gamma,
                Some(&l.self_attn.ln_beta),
                LN_EPS,
                &mut xn,
            );
            l.self_attn.q.apply(pool, &xn, t2, &mut q, false);
            l.self_attn.k.apply(pool, &xn, t2, &mut k, false);
            l.self_attn.v.apply(pool, &xn, t2, &mut v, false);
            scale_in_place(&mut q, scale);
            let mut cache = HeadCache::new(heads, hd, t2);
            cache.put_keys(&k, t2, 0);
            cache.put_values(&v, t2, 0);
            let (ctx, _) = attend(pool, &q, t2, &cache, t2, None, &vec![false; heads]);
            l.self_attn.out.apply(pool, &ctx, t2, &mut x, true);
            layer_norm(&x, t2, d, &l.ffn_ln_gamma, Some(&l.ffn_ln_beta), LN_EPS, &mut xn);
            l.fc1.apply(pool, &xn, t2, &mut hid, false);
            gelu(&mut hid);
            l.fc2.apply(pool, &hid, t2, &mut x, true);
        }
        let mut out = vec![0f32; t2 * d];
        layer_norm(&x, t2, d, &w.enc_ln_gamma, Some(&w.enc_ln_beta), LN_EPS, &mut out);
        Ok(out)
    }
}

impl WhisperNet for WhisperCpu {
    fn config(&self) -> &WhisperConfig {
        &self.w.cfg
    }

    fn name(&self) -> String {
        format!("cpu ({} threads, 8-lane float kernels)", self.pool.threads())
    }

    fn encode<'a>(&'a self, mel: &[Vec<f32>]) -> Result<Box<dyn WhisperSession + 'a>> {
        let enc = self.encoder(mel)?;
        Ok(Box::new(CpuSession::new(self, enc)))
    }
}

/// Keys and values of one attention block for every head: keys `[head][pos][hd]`, values transposed `[head][hd][pos]`,
/// `cap` positions per head (Java's `keysByHead` / `valuesByHead`). The cache can hold more positions than are in use:
/// the rows are `cap` long, and attention reads the first `len`.
struct HeadCache {
    heads: usize,
    hd: usize,
    cap: usize,
    k: Vec<f32>,
    vt: Vec<f32>,
}

impl HeadCache {
    fn new(heads: usize, hd: usize, cap: usize) -> HeadCache {
        HeadCache {
            heads,
            hd,
            cap,
            k: vec![0f32; heads * cap * hd],
            vt: vec![0f32; heads * hd * cap],
        }
    }

    /// Token-major `k[t * d + h * hd + e]` for the `n` tokens into head-major position `pos0 + t`.
    fn put_keys(&mut self, k: &[f32], n: usize, pos0: usize) {
        let (hd, cap) = (self.hd, self.cap);
        let d = self.heads * hd;
        for t in 0..n {
            for h in 0..self.heads {
                let dst = (h * cap + pos0 + t) * hd;
                self.k[dst..dst + hd].copy_from_slice(&k[t * d + h * hd..t * d + h * hd + hd]);
            }
        }
    }

    /// Token-major `v[t * d + h * hd + e]` into the transposed `vt[(h * hd + e) * cap + pos0 + t]`.
    fn put_values(&mut self, v: &[f32], n: usize, pos0: usize) {
        let (hd, cap) = (self.hd, self.cap);
        let d = self.heads * hd;
        for t in 0..n {
            for h in 0..self.heads {
                let src = t * d + h * hd;
                for e in 0..hd {
                    self.vt[h * hd * cap + e * cap + pos0 + t] = v[src + e];
                }
            }
        }
    }
}

/// Scaled dot-product attention of `n` query rows `q[t * d ..]` (already multiplied by 1/sqrt(hd), `d = heads * hd`)
/// over the first `len` keys of `cache`. Query `t` sees keys `0..len`, or with `causal_pos0 = Some(p)` keys
/// `0..min(len, p + t + 1)` (the decoder's causal self-attention over its cache).
///
/// Returns the context `[n][d]` and, for each head with `capture[h]`, its probabilities `[n][len]` (for the cross-attention
/// weights of word timestamps; empty for the others).
fn attend(
    pool: &ThreadPool,
    q: &[f32],
    n: usize,
    cache: &HeadCache,
    len: usize,
    causal_pos0: Option<usize>,
    capture: &[bool],
) -> (Vec<f32>, Vec<Vec<f32>>) {
    let (heads, hd, cap) = (cache.heads, cache.hd, cache.cap);
    let d = heads * hd;
    let blocks = n.div_ceil(QBLOCK);
    let tasks = heads * blocks;
    // one slot per task: its context block [nq][hd] and, if captured, its probabilities [nq][len]
    let slots: Vec<Mutex<(Vec<f32>, Vec<f32>)>> = (0..tasks).map(|_| Mutex::new((Vec::new(), Vec::new()))).collect();
    pool.for_range_fine(tasks, 1, |s, e| {
        for (task, slot) in slots.iter().enumerate().take(e).skip(s) {
            let h = task / blocks;
            let t0 = (task % blocks) * QBLOCK;
            let nq = QBLOCK.min(n - t0);
            let keys = &cache.k[h * cap * hd..];
            let vals = &cache.vt[h * hd * cap..];
            // S[t][j] = q_t . k_j, then the softmax over the visible keys, the rest zero
            let mut sc = vec![0f32; nq * len];
            for t in 0..nq {
                let qrow = &q[(t0 + t) * d + h * hd..(t0 + t) * d + h * hd + hd];
                let vis = match causal_pos0 {
                    Some(p) => len.min(p + t0 + t + 1),
                    None => len,
                };
                let row = &mut sc[t * len..(t + 1) * len];
                for j in 0..vis {
                    row[j] = vector::dot(qrow, &keys[j * hd..j * hd + hd]);
                }
                let max = row[..vis].iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
                let sum = vector::softmax_exp(&mut row[..vis], max);
                let inv = 1f32 / sum;
                for v in row[..vis].iter_mut() {
                    *v *= inv;
                }
                row[vis..].fill(0f32);
            }
            // O[t][e] = sum_j P[t][j] V[j][e], with V transposed: row e of the head is `vals[e * cap ..]`
            let mut ctx = vec![0f32; nq * hd];
            for t in 0..nq {
                let p = &sc[t * len..(t + 1) * len];
                for e in 0..hd {
                    ctx[t * hd + e] = vector::dot(&vals[e * cap..e * cap + len], p);
                }
            }
            let probs = if capture[h] { sc } else { Vec::new() };
            *slot.lock().expect("attention slot") = (ctx, probs);
        }
    });
    let mut out = vec![0f32; n * d];
    let mut probs_out: Vec<Vec<f32>> = (0..heads)
        .map(|h| if capture[h] { vec![0f32; n * len] } else { Vec::new() })
        .collect();
    for (task, slot) in slots.into_iter().enumerate() {
        let h = task / blocks;
        let t0 = (task % blocks) * QBLOCK;
        let nq = QBLOCK.min(n - t0);
        let (ctx, probs) = slot.into_inner().expect("attention slot");
        for t in 0..nq {
            let dst = (t0 + t) * d + h * hd;
            out[dst..dst + hd].copy_from_slice(&ctx[t * hd..(t + 1) * hd]);
        }
        if capture[h] {
            probs_out[h][t0 * len..(t0 + nq) * len].copy_from_slice(&probs);
        }
    }
    (out, probs_out)
}

/// One window's decoder: the encoder output, the cross-attention keys and values of every layer (made once), and the
/// self-attention cache that grows with the text.
struct CpuSession<'a> {
    net: &'a WhisperCpu,
    enc: Vec<f32>,
    /// `[layer]`: the encoder positions.
    cross: Vec<HeadCache>,
    /// `[layer]`: `target_pos` positions.
    self_cache: Vec<HeadCache>,
}

impl<'a> CpuSession<'a> {
    fn new(net: &'a WhisperCpu, enc: Vec<f32>) -> CpuSession<'a> {
        let w = &net.w;
        let c = &w.cfg;
        let (d, t2, heads, hd) = (c.d_model, c.source_pos, c.dec_heads, c.dec_head_dim());
        let mut cross = Vec::with_capacity(c.dec_layers);
        let mut self_cache = Vec::with_capacity(c.dec_layers);
        let mut k = vec![0f32; t2 * d];
        let mut v = vec![0f32; t2 * d];
        for layer in &w.dec {
            let a: &Attn = layer
                .cross
                .as_ref()
                .expect("decoder layers have cross-attention (WhisperWeights)");
            a.k.apply(&net.pool, &enc, t2, &mut k, false);
            a.v.apply(&net.pool, &enc, t2, &mut v, false);
            let mut hc = HeadCache::new(heads, hd, t2);
            hc.put_keys(&k, t2, 0);
            hc.put_values(&v, t2, 0);
            cross.push(hc);
            self_cache.push(HeadCache::new(heads, hd, c.target_pos));
        }
        CpuSession {
            net,
            enc,
            cross,
            self_cache,
        }
    }

    /// A session whose cross-attention keys / values were computed elsewhere (the GPU): each layer
    /// `[head][pos][hd]` keys and `[head][hd][pos]` values transposed (Java's `CpuSession(enc, crossK, crossVt)`).
    fn with_cross(
        net: &'a WhisperCpu,
        enc: Vec<f32>,
        cross_k: &[Vec<f32>],
        cross_vt: &[Vec<f32>],
    ) -> CpuSession<'a> {
        let c = &net.w.cfg;
        let (heads, hd, t2, target) = (c.dec_heads, c.dec_head_dim(), c.source_pos, c.target_pos);
        let mut cross = Vec::with_capacity(c.dec_layers);
        let mut self_cache = Vec::with_capacity(c.dec_layers);
        for (k, vt) in cross_k.iter().zip(cross_vt) {
            cross.push(HeadCache {
                heads,
                hd,
                cap: t2,
                k: k.clone(),
                vt: vt.clone(),
            });
            self_cache.push(HeadCache::new(heads, hd, target));
        }
        CpuSession {
            net,
            enc,
            cross,
            self_cache,
        }
    }

    /// `WhisperCpu.Session.run`: the decoder over `tokens` at positions `[pos, pos + n)`, the logits after the last one,
    /// and the cross-attention probabilities of the requested `(layer, head)` pairs.
    fn run(
        &mut self,
        tokens: &[usize],
        pos: usize,
        logits: &mut [f32],
        captures: &[(usize, usize)],
    ) -> Result<Vec<Vec<f32>>> {
        let net = self.net;
        let w = &net.w;
        let c = &w.cfg;
        let pool = &net.pool;
        let (d, heads, hd, ffn, t2) = (c.d_model, c.dec_heads, c.dec_head_dim(), c.dec_ffn, c.source_pos);
        let n = tokens.len();
        if n == 0 {
            return Err(Error::invalid("decoder called with no tokens"));
        }
        if pos + n > c.target_pos {
            return Err(Error::invalid(format!(
                "decoder positions {pos}..{} exceed {}",
                pos + n,
                c.target_pos
            )));
        }
        if logits.len() != c.vocab {
            return Err(Error::invalid(format!(
                "logits buffer has {} values, the vocabulary has {}",
                logits.len(),
                c.vocab
            )));
        }
        for &(layer, head) in captures {
            if layer >= c.dec_layers || head >= heads {
                return Err(Error::invalid(format!("no decoder head {layer}.{head}")));
            }
        }
        if let Some(&bad) = tokens.iter().find(|&&t| t >= c.vocab) {
            return Err(Error::invalid(format!(
                "token {bad} is outside the vocabulary of {}",
                c.vocab
            )));
        }

        let mut x = vec![0f32; n * d];
        for (t, &tok) in tokens.iter().enumerate() {
            let row = &mut x[t * d..(t + 1) * d];
            w.embed.row_into(tok, row);
            if c.scale_embedding {
                scale_in_place(row, (d as f64).sqrt() as f32);
            }
            add_in_place(row, &w.dec_pos[(pos + t) * d..(pos + t + 1) * d]);
        }
        let scale = (1.0 / (hd as f64).sqrt()) as f32;
        let mut xn = vec![0f32; n * d];
        let mut q = vec![0f32; n * d];
        let mut k = vec![0f32; n * d];
        let mut v = vec![0f32; n * d];
        let mut hid = vec![0f32; n * ffn];
        let mut captured: Vec<Vec<f32>> = vec![Vec::new(); captures.len()];
        for (li, layer) in w.dec.iter().enumerate() {
            // causal self-attention over the cache
            let sa = &layer.self_attn;
            layer_norm(&x, n, d, &sa.ln_gamma, Some(&sa.ln_beta), LN_EPS, &mut xn);
            sa.q.apply(pool, &xn, n, &mut q, false);
            sa.k.apply(pool, &xn, n, &mut k, false);
            sa.v.apply(pool, &xn, n, &mut v, false);
            scale_in_place(&mut q, scale);
            self.self_cache[li].put_keys(&k, n, pos);
            self.self_cache[li].put_values(&v, n, pos);
            let (ctx, _) = attend(
                pool,
                &q,
                n,
                &self.self_cache[li],
                pos + n,
                Some(pos),
                &vec![false; heads],
            );
            sa.out.apply(pool, &ctx, n, &mut x, true);

            // cross-attention over the encoder output
            let ca = layer
                .cross
                .as_ref()
                .expect("decoder layers have cross-attention (WhisperWeights)");
            layer_norm(&x, n, d, &ca.ln_gamma, Some(&ca.ln_beta), LN_EPS, &mut xn);
            ca.q.apply(pool, &xn, n, &mut q, false);
            scale_in_place(&mut q, scale);
            let mut capture = vec![false; heads];
            for &(layer_of, head) in captures {
                if layer_of == li {
                    capture[head] = true;
                }
            }
            let (ctx, probs) = attend(pool, &q, n, &self.cross[li], t2, None, &capture);
            for (i, &(layer_of, head)) in captures.iter().enumerate() {
                if layer_of == li {
                    captured[i] = probs[head].clone();
                }
            }
            ca.out.apply(pool, &ctx, n, &mut x, true);

            // feed-forward
            layer_norm(&x, n, d, &layer.ffn_ln_gamma, Some(&layer.ffn_ln_beta), LN_EPS, &mut xn);
            layer.fc1.apply(pool, &xn, n, &mut hid, false);
            gelu(&mut hid);
            layer.fc2.apply(pool, &hid, n, &mut x, true);
        }
        let mut last = vec![0f32; d];
        layer_norm(
            &x[(n - 1) * d..n * d],
            1,
            d,
            &w.dec_ln_gamma,
            Some(&w.dec_ln_beta),
            LN_EPS,
            &mut last,
        );
        w.embed.apply(pool, &last, 1, logits, false);
        Ok(captured)
    }
}

impl WhisperSession for CpuSession<'_> {
    fn decode(&mut self, tokens: &[usize], pos: usize, logits: &mut [f32]) -> Result<()> {
        self.run(tokens, pos, logits, &[]).map(|_| ())
    }

    fn cross_attention(&mut self, tokens: &[usize], heads: &[(usize, usize)]) -> Result<Vec<Vec<f32>>> {
        // from position 0, overwriting the cache, as Java; the logits are not needed
        let mut logits = vec![0f32; self.net.w.cfg.vocab];
        self.run(tokens, 0, &mut logits, heads)
    }

    fn encoder_output(&self) -> &[f32] {
        &self.enc
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scalar reference of `attend`: f64, one query at a time, no blocks, no vector kernels.
    #[allow(clippy::too_many_arguments)]
    fn attend_reference(
        q: &[f32],
        n: usize,
        heads: usize,
        hd: usize,
        k: &[f32],
        v: &[f32],
        len: usize,
        causal: Option<usize>,
    ) -> Vec<f32> {
        let d = heads * hd;
        let mut out = vec![0f32; n * d];
        for h in 0..heads {
            for t in 0..n {
                let vis = match causal {
                    Some(p) => len.min(p + t + 1),
                    None => len,
                };
                let mut s = vec![0f64; vis];
                for j in 0..vis {
                    s[j] = (0..hd)
                        .map(|e| q[t * d + h * hd + e] as f64 * k[j * d + h * hd + e] as f64)
                        .sum();
                }
                let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
                let z: f64 = e.iter().sum();
                for e_ in 0..hd {
                    out[t * d + h * hd + e_] =
                        (0..vis).map(|j| e[j] / z * v[j * d + h * hd + e_] as f64).sum::<f64>() as f32;
                }
            }
        }
        out
    }

    fn pseudo(n: usize, seed: u32) -> Vec<f32> {
        // a fixed hash of the index: values in [-1, 1), no dependence on the platform
        (0..n)
            .map(|i| {
                let x = (i as u32).wrapping_mul(2654435761).wrapping_add(seed).rotate_left(13);
                (x % 2001) as f32 / 1000.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn attention_matches_the_scalar_reference_causal_and_not() {
        // 2 heads of 8, 40 queries (two blocks of 32 and 8), 40 keys in a cache of 48 positions
        let (heads, hd, n, len, cap) = (2usize, 8usize, 40usize, 40usize, 48usize);
        let d = heads * hd;
        let q = pseudo(n * d, 1);
        let k = pseudo(len * d, 2);
        let v = pseudo(len * d, 3);
        let pool = ThreadPool::new(3);
        let mut cache = HeadCache::new(heads, hd, cap);
        cache.put_keys(&k, len, 0);
        cache.put_values(&v, len, 0);
        let (ctx, _) = attend(&pool, &q, n, &cache, len, None, &[false, false]);
        let want = attend_reference(&q, n, heads, hd, &k, &v, len, None);
        for (a, b) in ctx.iter().zip(&want) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        // causal: query t sees keys 0..=t (pos0 = 0, len = n)
        let (ctx, _) = attend(&pool, &q, n, &cache, len, Some(0), &[false, false]);
        let want = attend_reference(&q, n, heads, hd, &k, &v, len, Some(0));
        for (a, b) in ctx.iter().zip(&want) {
            assert!((a - b).abs() < 1e-5, "causal: {a} vs {b}");
        }
    }

    #[test]
    fn captured_probabilities_are_rows_that_sum_to_one() {
        let (heads, hd, n, len) = (2usize, 4usize, 35usize, 20usize);
        let d = heads * hd;
        let q = pseudo(n * d, 5);
        let k = pseudo(len * d, 6);
        let v = pseudo(len * d, 7);
        let pool = ThreadPool::new(2);
        let mut cache = HeadCache::new(heads, hd, len);
        cache.put_keys(&k, len, 0);
        cache.put_values(&v, len, 0);
        let (_, probs) = attend(&pool, &q, n, &cache, len, None, &[false, true]);
        assert!(probs[0].is_empty());
        for t in 0..n {
            let s: f32 = probs[1][t * len..(t + 1) * len].iter().sum();
            assert!((s - 1.0).abs() < 1e-5, "row {t} sums to {s}");
        }
    }

    #[test]
    fn a_mel_of_the_wrong_shape_is_an_argument_error() {
        let v = jllm_base::json::parse(r#"{"d_model":8,"encoder_layers":0,"decoder_layers":0,"encoder_attention_heads":2,
            "decoder_attention_heads":2,"num_mel_bins":4,"max_source_positions":3,"max_target_positions":2,"vocab_size":5}"#)
        .unwrap();
        let cfg = WhisperConfig::parse(&v).unwrap();
        assert_eq!(cfg.window_frames(), 6);
        let err = check_mel(&cfg, &vec![vec![0f32; 6]; 3]).unwrap_err();
        assert_eq!(err.to_string(), "mel must be 4 x 6, got 3 x 6");
    }
}
