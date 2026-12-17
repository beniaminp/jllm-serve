//! Port of `diffusion/Umt5Encoder.java`: the UMT5 encoder (`UMT5EncoderModel`, Wan's text encoder) on the CPU, with
//! its linear layers optionally quantized to int8 while the weights are read.
//!
//! Rust differences from Java (the numbers are the same):
//! * the cache file is read into one owned buffer and each linear layer keeps a byte range into it (no `mmap` in
//!   this module; `unsafe` is forbidden in the diffusion modules);
//! * the float and int8 dot products are plain scalar loops instead of the Vector API's 128-bit lanes, so results
//!   agree within float summation rounding.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::UNIX_EPOCH;

use jllm_base::{Error, Result, Value, json};

use super::checkpoint::Checkpoint;
use crate::javamath::{io_err, max_f32, round_f32};

/// The int8 copy of the linear layers, next to the float files: per layer its int8 rows, then its scales (LE f32).
pub const CACHE_FILE: &str = "jllm-q8.bin";
/// The index of [`CACHE_FILE`], written last.
pub const CACHE_INDEX: &str = "jllm-q8.json";
/// Bumped when the layout of the cache or the quantization changes.
pub const CACHE_VERSION: i64 = 1;
const GROUP: usize = 32;
const LINEARS: [&str; 7] = [
    "0.SelfAttention.q",
    "0.SelfAttention.k",
    "0.SelfAttention.v",
    "0.SelfAttention.o",
    "1.DenseReluDense.wi_0",
    "1.DenseReluDense.wi_1",
    "1.DenseReluDense.wo",
];

#[derive(Clone)]
enum QBytes {
    Owned(Arc<Vec<i8>>),
    Cached { data: Arc<Vec<u8>>, offset: usize },
}

impl QBytes {
    fn get(&self, i: usize) -> i8 {
        match self {
            QBytes::Owned(v) => v[i],
            QBytes::Cached { data, offset } => data[offset + i] as i8,
        }
    }
}

/// A linear layer `y = x·Wᵀ` with `W [n, k]`: float, or int8 groups with scales.
struct Lin {
    n: usize,
    k: usize,
    w: Option<Vec<f32>>,
    q: Option<QBytes>,
    scales: Option<Vec<f32>>,
}

impl Lin {
    /// `out[t][n] = Σ_k x[t][k] · W[n][k]` for `rows` token rows.
    fn apply(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut out = vec![0f32; rows * self.n];
        for o in 0..self.n {
            for t in 0..rows {
                out[t * self.n + o] = if self.w.is_some() {
                    self.dot_f(o, x, t * self.k)
                } else {
                    self.dot_q(o, x, t * self.k)
                };
            }
        }
        out
    }

    fn dot_f(&self, o: usize, x: &[f32], xo: usize) -> f32 {
        let w = self.w.as_ref().unwrap();
        let base = o * self.k;
        let mut s = 0f32;
        for i in 0..self.k {
            s += w[base + i] * x[xo + i];
        }
        s
    }

    fn dot_q(&self, o: usize, x: &[f32], xo: usize) -> f32 {
        let q = self.q.as_ref().unwrap();
        let scales = self.scales.as_ref().unwrap();
        let base = o * self.k;
        let groups = self.k / GROUP;
        let mut total = 0f32;
        for g in 0..groups {
            let mut p = 0f32;
            for j in 0..GROUP {
                p += f32::from(q.get(base + g * GROUP + j)) * x[xo + g * GROUP + j];
            }
            total += scales[o * groups + g] * p;
        }
        total
    }
}

struct Layer {
    n1: Vec<f32>,
    q: Arc<Lin>,
    k: Arc<Lin>,
    v: Arc<Lin>,
    o: Arc<Lin>,
    bias: Vec<f32>,
    n2: Vec<f32>,
    wi0: Arc<Lin>,
    wi1: Arc<Lin>,
    wo: Arc<Lin>,
}

/// The UMT5 encoder (Java `Umt5Encoder`).
pub struct Umt5Encoder {
    pub d_model: usize,
    pub heads: usize,
    d_kv: usize,
    d_ff: usize,
    buckets: i32,
    max_distance: i32,
    eps: f32,
    q8: bool,
    embed: jllm_formats::safetensors::Tensor,
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
    resident_bytes: u64,
    from_cache: bool,
    _ckpt: Checkpoint,
}

impl Umt5Encoder {
    pub fn new(dir: &Path, q8: bool) -> Result<Umt5Encoder> {
        Umt5Encoder::with_cache(dir, q8, false)
    }

    /// `cache` with `q8`: use [`CACHE_FILE`] when it was written from the same float files, else quantize them and
    /// write it (best effort); without `q8` it has no effect.
    pub fn with_cache(dir: &Path, q8: bool, cache: bool) -> Result<Umt5Encoder> {
        let ckpt = Checkpoint::open(dir, "model")?;
        let d_model = ckpt.get_int("d_model", 4096) as usize;
        let heads = ckpt.get_int("num_heads", 64) as usize;
        let d_kv = ckpt.get_int("d_kv", 64) as usize;
        let d_ff = ckpt.get_int("d_ff", 10240) as usize;
        let buckets = ckpt.get_int("relative_attention_num_buckets", 32);
        let max_distance = ckpt.get_int("relative_attention_max_distance", 128);
        let eps = ckpt.get_double("layer_norm_epsilon", 1e-6) as f32;
        let nl = ckpt.get_int("num_layers", 24) as usize;
        let proj = ckpt.get_string("feed_forward_proj", "gated-gelu");
        if proj != "gated-gelu"
            || !d_model.is_multiple_of(GROUP)
            || !d_ff.is_multiple_of(GROUP)
            || !(d_kv * heads).is_multiple_of(GROUP)
        {
            return Err(io_err(format!("unsupported UMT5 configuration in {}", dir.display())));
        }
        let cache_state = if q8 && cache { open_cache(&ckpt, dir, nl)? } else { None };
        let from_cache = cache_state.is_some();
        let mut resident_bytes = 0u64;
        let mut order: Vec<(String, Arc<Lin>)> = Vec::new();
        let mut load_lin = |name: &str| -> Result<Arc<Lin>> {
            let lin = match &cache_state {
                Some(state) => cached_lin(&state.tensors, name, &state.data, &mut resident_bytes)?,
                None => quantized_lin(&ckpt, name, q8, &mut resident_bytes)?,
            };
            let lin = Arc::new(lin);
            order.push((name.to_string(), Arc::clone(&lin)));
            Ok(lin)
        };
        let embed = if ckpt.has("shared.weight") {
            ckpt.get("shared.weight")?.clone()
        } else {
            ckpt.get("encoder.embed_tokens.weight")?.clone()
        };
        let mut layers = Vec::with_capacity(nl);
        let mut resident_vectors = 0u64;
        for i in 0..nl {
            let p = format!("encoder.block.{i}.layer.");
            let vec = |name: &str, resident: &mut u64| -> Result<Vec<f32>> {
                let v = ckpt.get(name)?.to_float_vec()?;
                *resident += (v.len() * 4) as u64;
                Ok(v)
            };
            let n1 = vec(&format!("{p}0.layer_norm.weight"), &mut resident_vectors)?;
            let q = load_lin(&format!("{p}0.SelfAttention.q.weight"))?;
            let k = load_lin(&format!("{p}0.SelfAttention.k.weight"))?;
            let v = load_lin(&format!("{p}0.SelfAttention.v.weight"))?;
            let o = load_lin(&format!("{p}0.SelfAttention.o.weight"))?;
            let bias = vec(
                &format!("{p}0.SelfAttention.relative_attention_bias.weight"),
                &mut resident_vectors,
            )?;
            let n2 = vec(&format!("{p}1.layer_norm.weight"), &mut resident_vectors)?;
            let wi0 = load_lin(&format!("{p}1.DenseReluDense.wi_0.weight"))?;
            let wi1 = load_lin(&format!("{p}1.DenseReluDense.wi_1.weight"))?;
            let wo = load_lin(&format!("{p}1.DenseReluDense.wo.weight"))?;
            layers.push(Layer { n1, q, k, v, o, bias, n2, wi0, wi1, wo });
        }
        let final_norm = ckpt
            .get("encoder.final_layer_norm.weight")?
            .to_float_vec()?;
        resident_bytes += resident_vectors + (final_norm.len() * 4) as u64;
        if q8 && cache && !from_cache
            && let Err(e) = write_cache(dir, &ckpt, &order)
        {
            eprintln!(
                "warning: could not write the int8 copy of the UMT5 encoder to {}: {e} (the next run quantizes the float32 weights again)",
                dir.display()
            );
        }
        Ok(Umt5Encoder {
            d_model,
            heads,
            d_kv,
            d_ff,
            buckets,
            max_distance,
            eps,
            q8,
            embed,
            layers,
            final_norm,
            resident_bytes,
            from_cache,
            _ckpt: ckpt,
        })
    }

    /// True when the linear layers were read from [`CACHE_FILE`] rather than quantized from the float files.
    pub fn from_cache(&self) -> bool {
        self.from_cache
    }

    /// Bytes of weights held in memory (the embedding table stays in the file mapping).
    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    fn rms(&self, x: &[f32], rows: usize, w: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; x.len()];
        let d = self.d_model;
        for r in 0..rows {
            let mut q = 0f64;
            for j in 0..d {
                let v = x[r * d + j];
                q += f64::from(v) * f64::from(v);
            }
            let rstd = (1.0 / (q / d as f64 + f64::from(self.eps)).sqrt()) as f32;
            for j in 0..d {
                out[r * d + j] = w[j] * (x[r * d + j] * rstd);
            }
        }
        out
    }

    /// T5's bidirectional bucket of the relative position `memory − query`.
    pub fn bucket(&self, rel: i32) -> i32 {
        let nb = self.buckets / 2;
        let b = if rel > 0 { nb } else { 0 };
        let r = rel.unsigned_abs() as i32;
        let max_exact = nb / 2;
        if r < max_exact {
            return b + r;
        }
        let ratio = (r as f64 / max_exact as f64).ln()
            / (self.max_distance as f64 / max_exact as f64).ln()
            * (nb - max_exact) as f64;
        b + (max_exact + ratio as i32).min(nb - 1)
    }

    /// The encoder's last hidden states `[ids.length, dModel]` for the token ids (no padding).
    pub fn encode(&self, ids: &[i32]) -> Result<Vec<f32>> {
        let l = ids.len();
        let d = self.d_model;
        let mut x = vec![0f32; l * d];
        let vocab_rows = self.embed.numel() / d;
        for i in 0..l {
            let id = ids[i];
            if id < 0 || id as usize >= vocab_rows {
                return Err(Error::invalid(format!("token id {id} is outside the embedding table")));
            }
            let start = id as usize * d;
            self.embed
                .to_float(start, &mut x[i * d..(i + 1) * d])?;
        }
        let inner = self.heads * self.d_kv;
        let dkv = self.d_kv;
        for ly in &self.layers {
            let n1 = self.rms(&x, l, &ly.n1);
            let q = ly.q.apply(&n1, l);
            let k = ly.k.apply(&n1, l);
            let v = ly.v.apply(&n1, l);
            let mut ctx = vec![0f32; l * inner];
            for h in 0..self.heads {
                let mut s = vec![0f32; l];
                for i in 0..l {
                    let mut mx = f32::NEG_INFINITY;
                    for j in 0..l {
                        let mut dot = 0f32;
                        for c in 0..dkv {
                            dot += q[i * inner + h * dkv + c] * k[j * inner + h * dkv + c];
                        }
                        dot += ly.bias[(self.bucket(j as i32 - i as i32) * self.heads as i32 + h as i32) as usize];
                        s[j] = dot;
                        mx = max_f32(mx, dot);
                    }
                    let mut sum = 0f32;
                    for j in 0..l {
                        s[j] = f64::from(s[j] - mx).exp() as f32;
                        sum += s[j];
                    }
                    for j in 0..l {
                        let p = s[j] / sum;
                        for c in 0..dkv {
                            ctx[i * inner + h * dkv + c] += p * v[j * inner + h * dkv + c];
                        }
                    }
                }
            }
            let o = ly.o.apply(&ctx, l);
            for i in 0..x.len() {
                x[i] += o[i];
            }
            let n2 = self.rms(&x, l, &ly.n2);
            let mut g = ly.wi0.apply(&n2, l);
            let u = ly.wi1.apply(&n2, l);
            for i in 0..g.len() {
                let a = g[i];
                let inner_arg = a + 0.044715f32 * a * a * a;
                let th = (0.7978845608028654f64 * f64::from(inner_arg)).tanh() as f32;
                let gelu = 0.5f32 * a * (1f32 + th);
                g[i] = gelu * u[i];
            }
            let f = ly.wo.apply(&g, l);
            for i in 0..x.len() {
                x[i] += f[i];
            }
        }
        Ok(self.rms(&x, l, &self.final_norm))
    }

    /// The number of quantization groups (`k / GROUP`), useful for cache checks.
    pub fn group() -> usize {
        GROUP
    }

    pub fn q8(&self) -> bool {
        self.q8
    }

    pub fn d_ff(&self) -> usize {
        self.d_ff
    }
}

struct CacheState {
    data: Arc<Vec<u8>>,
    tensors: HashMap<String, Value>,
}

fn linear_names(layers: usize) -> Vec<String> {
    let mut names = Vec::new();
    for i in 0..layers {
        for l in LINEARS {
            names.push(format!("encoder.block.{i}.layer.{l}.weight"));
        }
    }
    names
}

fn sources(ckpt: &Checkpoint) -> Result<Value> {
    let mut out = Vec::new();
    for f in ckpt.files() {
        let meta = fs::metadata(f)?;
        let modified = meta
            .modified()?
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0);
        let name = f.file_name().and_then(|s| s.to_str()).unwrap_or("");
        out.push(Value::obj([
            ("file", Value::Str(name.to_string())),
            ("size", Value::from(meta.len() as i64)),
            ("modified", Value::from(modified)),
        ]));
    }
    Ok(Value::Array(out))
}

fn reject(dir: &Path, why: &str) -> Option<CacheState> {
    eprintln!(
        "UMT5: not using the int8 copy in {} ({why}); quantizing the float32 weights again",
        dir.display()
    );
    None
}

fn open_cache(ckpt: &Checkpoint, dir: &Path, layers: usize) -> Result<Option<CacheState>> {
    let idx = dir.join(CACHE_INDEX);
    let bin = dir.join(CACHE_FILE);
    if !idx.is_file() || !bin.is_file() {
        return Ok(None);
    }
    let index = match fs::read_to_string(&idx).ok().and_then(|t| json::parse(&t).ok()) {
        Some(v) => v,
        None => return Ok(reject(dir, "its index does not parse")),
    };
    let size = fs::metadata(&bin)?.len() as i64;
    let version = index.num("version", -1);
    let group = index.num("group", -1);
    if version != CACHE_VERSION || group != GROUP as i64 {
        return Ok(reject(dir, "another version"));
    }
    let src = sources(ckpt)?;
    let index_sources = index.get("sources").cloned().unwrap_or(Value::Null);
    if json::write(&index_sources) != json::write(&src) {
        return Ok(reject(dir, "the float32 files changed"));
    }
    let bytes = index.num("bytes", -1);
    if bytes != size {
        return Ok(reject(
            dir,
            &format!("the file is {size} bytes, not {bytes}"),
        ));
    }
    let Some(tensors) = index.map("tensors") else {
        return Ok(reject(dir, "its index has no tensors"));
    };
    for name in linear_names(layers) {
        let Some(e) = tensors.get(&name) else {
            return Ok(reject(dir, &format!("no entry for {name}")));
        };
        if !ckpt.has(&name) {
            return Ok(reject(dir, &format!("no entry for {name}")));
        }
        let t = ckpt.get(&name)?;
        let n = e.num("n", -1);
        let k = e.num("k", -1);
        let q = e.num("q", -1);
        let sc = e.num("s", -1);
        let fits = t.shape.len() == 2
            && n == t.shape[0]
            && k == t.shape[1]
            && q >= 0
            && sc >= 0
            && q + n * k <= size
            && sc + n * (k / GROUP as i64) * 4 <= size;
        if !fits {
            return Ok(reject(dir, &format!("the entry of {name} does not fit")));
        }
    }
    let data = Arc::new(fs::read(&bin)?);
    let tensors: HashMap<String, Value> = tensors.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    Ok(Some(CacheState { data, tensors }))
}

fn cached_lin(
    cache: &HashMap<String, Value>,
    name: &str,
    data: &Arc<Vec<u8>>,
    resident: &mut u64,
) -> Result<Lin> {
    let e = cache
        .get(name)
        .ok_or_else(|| Error::invalid(format!("cache index has no entry for {name}")))?;
    let n = e.num("n", -1) as usize;
    let k = e.num("k", -1) as usize;
    let q = e.num("q", -1) as usize;
    let sc = e.num("s", -1) as usize;
    let groups = k / GROUP;
    let mut scales = vec![0f32; n * groups];
    for (i, s) in scales.iter_mut().enumerate() {
        let o = sc + i * 4;
        *s = f32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
    }
    *resident += (n * k + scales.len() * 4) as u64;
    Ok(Lin {
        n,
        k,
        w: None,
        q: Some(QBytes::Cached { data: Arc::clone(data), offset: q }),
        scales: Some(scales),
    })
}

fn quantized_lin(
    ckpt: &Checkpoint,
    name: &str,
    q8: bool,
    resident: &mut u64,
) -> Result<Lin> {
    let t = ckpt.get(name)?;
    if t.shape.len() != 2 {
        return Err(Error::invalid(format!("UMT5 linear {name} is not 2-dimensional")));
    }
    let n = t.shape[0] as usize;
    let k = t.shape[1] as usize;
    if !q8 {
        let w = t.to_float_vec()?;
        *resident += (w.len() * 4) as u64;
        return Ok(Lin { n, k, w: Some(w), q: None, scales: None });
    }
    let mut q = vec![0i8; n * k];
    let groups = k / GROUP;
    let mut scales = vec![0f32; n * groups];
    let mut row = vec![0f32; k];
    for o in 0..n {
        t.to_float(o * k, &mut row)?;
        for g in 0..groups {
            let mut amax = 0f32;
            for j in 0..GROUP {
                amax = max_f32(amax, row[g * GROUP + j].abs());
            }
            let s = amax / 127f32;
            scales[o * groups + g] = s;
            let inv = if s == 0f32 { 0f32 } else { 1f32 / s };
            for j in 0..GROUP {
                let v = round_f32(row[g * GROUP + j] * inv).clamp(-127, 127);
                q[o * k + g * GROUP + j] = v as i8;
            }
        }
    }
    *resident += (n * k + scales.len() * 4) as u64;
    Ok(Lin { n, k, w: None, q: Some(QBytes::Owned(Arc::new(q))), scales: Some(scales) })
}

fn align(off: u64) -> u64 {
    (off + 63) & !63u64
}

fn write_cache(dir: &Path, ckpt: &Checkpoint, lins: &[(String, Arc<Lin>)]) -> Result<()> {
    let bin = dir.join(CACHE_FILE);
    let idx = dir.join(CACHE_INDEX);
    let part = dir.join(format!("{CACHE_FILE}.partial"));
    let idx_part = dir.join(format!("{CACHE_INDEX}.partial"));
    let run = || -> Result<()> {
        if idx.exists() {
            let _ = fs::remove_file(&idx);
        }
        let mut need = 0u64;
        for (_, l) in lins {
            need = align(align(need + (l.n * l.k) as u64) + (l.scales.as_ref().map_or(0, Vec::len) * 4) as u64);
        }
        // Java also checks the file store's free space and skips writing when less than 1 GB would remain; that
        // probe (`FileStore.getUsableSpace`) has no safe std twin here, so a full disk just makes the write fail
        // and report a warning (documented in rust/docs/25-diffusion.md).
        let _ = need;
        let mut file = fs::File::create(&part)?;
        let mut tensors = Vec::new();
        let mut pos = 0u64; // end of the bytes written so far
        let mut off = 0u64; // aligned start of the next layer's int8 rows
        for (name, l) in lins {
            let q_off = off;
            if q_off > pos {
                file.write_all(&vec![0u8; (q_off - pos) as usize])?;
                pos = q_off;
            }
            match &l.q {
                Some(QBytes::Owned(bytes)) => {
                    let raw: Vec<u8> = bytes.iter().map(|&v| v as u8).collect();
                    file.write_all(&raw)?;
                }
                Some(QBytes::Cached { data, offset }) => {
                    file.write_all(&data[*offset..*offset + l.n * l.k])?;
                }
                None => return Err(Error::invalid("cache writer: linear has no int8 rows")),
            }
            pos += (l.n * l.k) as u64;
            let sc_off = align(pos);
            if sc_off > pos {
                file.write_all(&vec![0u8; (sc_off - pos) as usize])?;
                pos = sc_off;
            }
            let scales = l.scales.as_ref().unwrap();
            let mut sb = Vec::with_capacity(scales.len() * 4);
            for &s in scales {
                sb.extend_from_slice(&s.to_le_bytes());
            }
            file.write_all(&sb)?;
            pos += sb.len() as u64;
            off = align(pos);
            tensors.push((
                name.clone(),
                Value::obj([
                    ("n", Value::from(l.n as i64)),
                    ("k", Value::from(l.k as i64)),
                    ("q", Value::from(q_off as i64)),
                    ("s", Value::from(sc_off as i64)),
                ]),
            ));
        }
        file.flush()?;
        file.sync_all()?;
        let bytes = pos as i64;
        drop(file);
        let _ = fs::remove_file(&bin);
        fs::rename(&part, &bin)?;
        let index = Value::obj([
            ("version", Value::from(CACHE_VERSION)),
            ("group", Value::from(GROUP as i64)),
            ("sources", sources(ckpt)?),
            ("bytes", Value::from(bytes)),
            ("tensors", Value::Object(tensors.into_iter().collect())),
        ]);
        fs::write(&idx_part, json::write(&index))?;
        let _ = fs::remove_file(&idx);
        fs::rename(&idx_part, &idx)?;
        eprintln!(
            "UMT5: wrote the int8 copy of the text encoder ({:.1} GB) to {}; later runs map it",
            bytes as f64 / 1e9,
            bin.display()
        );
        Ok(())
    };
    match run() {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = fs::remove_file(&part);
            let _ = fs::remove_file(&idx_part);
            Err(e)
        }
    }
}


