//! Start-up self-check of the Metal backend's newer kernels on the device it runs on.
//!
//! Port of `metal/MetalTuner.java` (docs/08 §8.14, work package X5). Each candidate runs next to the established kernel
//! it replaces on synthetic data of the model's shapes and is used only if its output agrees (relative error below
//! 1e-3 of the output's magnitude) and, on a real GPU, if it is faster. The decisions are cached in a Java
//! `java.util.Properties` file (`~/.cache/jllm/metal-tuning.properties`), keyed by device, kernel source and shape, so
//! the check runs once. The key uses `Metal.sourceHash` (Java's `String.hashCode` of the kernel source) and the file is
//! written in the format Java reads back ([`crate::java::store_properties`]).
//!
//! Ported so far:
//!
//! * [`Tuner::decode_attention`]: `attention_dec` against `attention_t` (`MetalTuner#decodeAttention`);
//! * [`Tuner::decide`]: the flash prefill forms (`attention_fa` / `attention_fb`, and `attention_fa_q4` through the q4
//!   path) and flash decoding (`MetalTuner.decide`);
//! * [`Tuner::decode_threads`]: the threadgroup size of the single-token matmul (`MetalTuner.decodeThreads`).
//!
//! Not ported: [`Tuner::prefill_matmuls`] (the half-weight MMA choices), which walks the model's `ModelWeights` and the
//! matrix shapes of every layer. Its types live in `jllm-model`, which this crate does not depend on until the Metal
//! backends are wired (X3). It is `unimplemented!`.

use crate::constants::{FLASH_MAX_SPLITS, MM_THREADS};
use crate::device::Result;
use crate::java::{JavaRandom, store_properties};
use crate::kernels::{AttnExtra, KvDtype, MetalKernels, Q4_GROUP, Q4Ring, flash_prefill_fits};
use crate::metal::Buffer;
use jllm_formats::QTensor;
use jllm_formats::halves::f32_to_f16;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

/// The comment written at the top of the cache file (Java's `store(out, comment)`).
pub const CACHE_COMMENT: &str = "jllm Metal kernel self-check: device|kernel source|head dim|group|cache type";

/// A tri-state choice: the self-check decides (`Auto`), or the user forced it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Force {
    #[default]
    Auto,
    On,
    Off,
}

impl Force {
    /// The property value: `auto`, or a boolean (`Boolean.parseBoolean`: anything but `true` is false).
    pub fn parse(s: &str) -> Force {
        if s == "auto" {
            Force::Auto
        } else if s.eq_ignore_ascii_case("true") {
            Force::On
        } else {
            Force::Off
        }
    }
}

/// `-Djllm.metal.flashPrefillKernel=auto|fa|fb`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FlashForm {
    #[default]
    Auto,
    Fa,
    Fb,
}

impl FlashForm {
    pub fn parse(s: &str) -> FlashForm {
        match s {
            "auto" => FlashForm::Auto,
            "fb" => FlashForm::Fb,
            _ => FlashForm::Fa,
        }
    }
}

/// The forced choices of the Java tunables (`jllm.metal.flashPrefill`, `flashDecode`, `flashPrefillKernel`,
/// `decodeAttention`). All `Auto` by default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TunerConfig {
    pub flash_prefill: Force,
    pub flash_decode: Force,
    pub flash_form: FlashForm,
    pub decode_attention: Force,
    /// `-Djllm.metal.decodeThreads` (64, 128 or 256); `None` = measured.
    pub decode_threads: Option<i32>,
}

/// The attention shape the check is run for (the parts of Java's `Attention.Gqa` the tuner reads).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GqaDims {
    pub heads: i32,
    pub kv_heads: i32,
    pub head_dim: i32,
}

impl GqaDims {
    /// `heads * headDim`.
    pub fn q_dim(&self) -> i32 {
        self.heads * self.head_dim
    }

    /// `kvHeads * headDim`.
    pub fn kv_dim(&self) -> i32 {
        self.kv_heads * self.head_dim
    }
}

/// What the flash check decided, and a line for the log (Java `MetalTuner.Decision`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decision {
    pub flash_prefill: bool,
    pub flash_decode: bool,
    pub note: String,
}

/// The established kernels, used when nothing is measured: the decisions the tuner makes when a new kernel is rejected
/// (`attention_t` for decode, no flash decoding, `attention_fa` for prefill chunks, the f32 prefill matmuls).
#[derive(Clone, Debug, PartialEq)]
pub struct TunerDecisions {
    pub decode_attention: bool,
    pub flash_decode: bool,
    pub flash_prefill: bool,
    pub flash_prefill_kernel: &'static str,
    pub decode_threads: i32,
}

/// Outcome of one candidate against its reference.
#[derive(Clone, Copy, Debug)]
struct Verdict {
    use_it: bool,
    ms: f64,
}

impl Verdict {
    const NO: Verdict = Verdict { use_it: false, ms: f64::MAX };
}

/// Cache key: the Java code replaces spaces, `=` and `:` (they would break the properties file).
fn cache_key(parts: &str) -> String {
    parts.replace([' ', '=', ':'], "_")
}

/// Java's enum name of a cache type (`KvDtype.toString()`).
fn kv_name(kv: KvDtype) -> &'static str {
    match kv {
        KvDtype::F32 => "F32",
        KvDtype::F16 => "F16",
        KvDtype::Q8 => "Q8",
        KvDtype::Q4 => "Q4",
    }
}

/// Bytes of one stored element of the cache type (the divisor of `KvDtype.rowStride`).
fn elem_bytes(kv: KvDtype) -> i64 {
    match kv {
        KvDtype::F32 => 4,
        KvDtype::F16 => 2,
        KvDtype::Q8 | KvDtype::Q4 => 1,
    }
}

/// `KvDtype.rowStride(width, heads)`: the cache row stride in elements (bytes for q8 and q4, with their scales).
fn row_stride(kv: KvDtype, width: i32, heads: i32) -> i32 {
    (kv.row_bytes(width, heads) / elem_bytes(kv)) as i32
}

/// `Math.max(float, float)`: NaN wins (Rust's `max` would drop it).
fn jmax(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() { f32::NAN } else { a.max(b) }
}

/// Java's `%.1e` of a float (the log's max diff).
fn java_e1(x: f32) -> String {
    crate::java::sci_f32(x, 1)
}

/// Fills `rows` rows of `width` values in the layout a cache of type `kv` stores them in, as `MetalTuner.fill` does
/// (the same random draws, in the same order: the Java loop draws one float per value whatever the type).
fn fill_bytes(rnd: &mut JavaRandom, rows: usize, kv: KvDtype, heads: i32, width: i32) -> Vec<u8> {
    let rb = kv.row_bytes(width, heads) as usize;
    let w = width as usize;
    let mut out = vec![0u8; rows * rb];
    for r in 0..rows {
        let o = r * rb;
        for i in 0..w {
            let v: f32 = rnd.next_float() * 2.0 - 1.0;
            match kv {
                KvDtype::F32 => out[o + 4 * i..o + 4 * i + 4].copy_from_slice(&v.to_le_bytes()),
                KvDtype::F16 => out[o + 2 * i..o + 2 * i + 2].copy_from_slice(&f32_to_f16(v).to_le_bytes()),
                KvDtype::Q8 => {
                    // Math.round(v * 127): floor(x + 0.5), then the low byte
                    let x = v * 127.0;
                    let rounded = (x as f64 + 0.5).floor() as i64 as i32;
                    out[o + i] = rounded as i8 as u8;
                }
                KvDtype::Q4 => {
                    if i < w / 2 {
                        out[o + i] = rnd.next_int_bound(256) as u8; // random codes
                    } else if i < w / 2 + w / Q4_GROUP as usize {
                        // scales between 0.5 / 8 and 1.5 / 8
                        let s = (0.5f32 + rnd.next_float()) / 8.0;
                        let at = o + w / 2 + 2 * (i - w / 2);
                        out[at..at + 2].copy_from_slice(&f32_to_f16(s).to_le_bytes());
                    }
                }
            }
        }
        if kv == KvDtype::Q8 {
            for h in 0..heads as usize {
                // per-head scales between 0.5 / 127 and 1.5 / 127
                let s = (0.5f32 + rnd.next_float()) / 127.0;
                let at = o + w + 4 * h;
                out[at..at + 4].copy_from_slice(&s.to_le_bytes());
            }
        }
    }
    out
}

/// The first `n` bytes of `buf`.
fn bytes_of(buf: &Buffer, n: usize) -> Vec<u8> {
    let mut v = vec![0u8; n];
    buf.read_bytes(0, &mut v);
    v
}

/// Writes [`fill_bytes`] into the start of `buf`.
fn fill(rnd: &mut JavaRandom, buf: &Buffer, rows: usize, kv: KvDtype, heads: i32, width: i32) {
    buf.write_bytes(0, &fill_bytes(rnd, rows, kv, heads, width));
}

/// Best of `reps` timed runs of `run`, in milliseconds (`MetalTuner.time`): each run is one command buffer.
fn time(k: &mut MetalKernels, reps: usize, run: &mut dyn FnMut(&mut MetalKernels) -> Result<()>) -> Result<f64> {
    let mut best = f64::MAX;
    for _ in 0..reps {
        k.begin()?;
        let t0 = Instant::now();
        let r = run(k).and_then(|()| k.commit_and_wait());
        if let Err(e) = r {
            k.abort(); // an un-ended encoder would make Metal abort the process on release
            return Err(e);
        }
        best = best.min(t0.elapsed().as_secs_f64() * 1e3);
    }
    Ok(best)
}

/// Result of the decode attention check (before the decision).
struct DecodeCheck {
    correct: bool,
    diff: f32,
    t_cand: [f64; 2],
    t_ref: [f64; 2],
}

/// The tuner: the cache file, the forced choices, and this process's decode attention decisions (Java's static
/// `DEC_DECISIONS`: one answer per process, so backends that must agree bit for bit never see two).
pub struct Tuner {
    cache_path: PathBuf,
    pub cfg: TunerConfig,
    decided: Mutex<HashMap<String, bool>>,
}

impl Tuner {
    /// `~/.cache/jllm/metal-tuning.properties` (Java's `user.home`).
    pub fn default_cache_path() -> PathBuf {
        let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
        home.join(".cache").join("jllm").join("metal-tuning.properties")
    }

    pub fn new(cache_path: impl Into<PathBuf>, cfg: TunerConfig) -> Tuner {
        Tuner { cache_path: cache_path.into(), cfg, decided: Mutex::new(HashMap::new()) }
    }

    pub fn cache_path(&self) -> &Path {
        &self.cache_path
    }

    /// The cache file as a map (empty when it is missing or unreadable: the check then simply runs again).
    pub fn load_cache(&self) -> BTreeMap<String, String> {
        match fs::read_to_string(&self.cache_path) {
            Ok(text) => jllm_base::properties::parse(&text).unwrap_or_default(),
            Err(_) => BTreeMap::new(),
        }
    }

    /// Writes the cache file; failures are ignored (the check runs again next time).
    pub fn store_cache(&self, map: &BTreeMap<String, String>) {
        if let Some(parent) = self.cache_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(&self.cache_path, store_properties(map, CACHE_COMMENT));
    }

    /// The established kernels (no measuring).
    pub fn established() -> TunerDecisions {
        TunerDecisions {
            decode_attention: false,
            flash_decode: false,
            flash_prefill: true,
            flash_prefill_kernel: "attention_fa",
            decode_threads: MM_THREADS,
        }
    }

    /// Applies the established decisions to `k` (what the tuner would write without measuring).
    pub fn apply_established(k: &mut MetalKernels) {
        let d = Tuner::established();
        k.decode_threads = d.decode_threads;
        k.flash_prefill_kernel = d.flash_prefill_kernel.to_string();
        k.hmma_choice.clear();
        k.hmma_force = None;
    }

    /// `MetalTuner.prefillMatmuls`: the half-weight MMA choice of every prefill matrix shape. Not ported (WP X5): it walks
    /// the model's `ModelWeights` (the `jllm-model` types), which this crate does not depend on yet.
    pub fn prefill_matmuls(&self, _k: &mut MetalKernels) -> ! {
        unimplemented!("MetalTuner.prefillMatmuls walks ModelWeights (jllm-model), not a dependency here yet — WP X5")
    }

    /// Whether `attention_dec` runs on this device: it must agree with `attention_t` (relative error below 1e-3 of the
    /// output's magnitude) and be at least 3 % faster over a long context (2048 keys) and not slower over a short one
    /// (400). On the emulator agreement alone decides. Cached per device, kernel source, head shape, cache type and chunk.
    pub fn decode_attention(
        &self,
        k: &mut MetalKernels,
        g: GqaDims,
        kv: KvDtype,
        attn_kernel: &str,
        attn_group: i32,
    ) -> Result<bool> {
        match self.cfg.decode_attention {
            Force::On => return Ok(true),
            Force::Off => return Ok(false),
            Force::Auto => {}
        }
        if self.cfg.flash_decode == Force::On {
            return Ok(false); // the user asked for the other split kernel
        }
        let key = cache_key(&format!(
            "{}|{}|decattn|hd{}|{}x{}|{}|c{}",
            k.metal.device_name(),
            k.metal.source_hash,
            g.head_dim,
            g.heads,
            g.kv_heads,
            kv_name(kv),
            k.dec_chunk
        ));
        if let Some(v) = self.decided.lock().unwrap_or_else(|p| p.into_inner()).get(&key) {
            return Ok(*v);
        }
        let mut cache = self.load_cache();
        if let Some(c) = cache.get(&key) {
            let v = c == "1";
            self.decided.lock().unwrap_or_else(|p| p.into_inner()).insert(key, v);
            return Ok(v);
        }
        let emu = k.metal.is_emulator();
        let (use_it, log) = match self.check_decode_attention(k, g, kv, attn_kernel, attn_group) {
            Ok(c) => {
                let use_it = c.correct && (emu || (c.t_cand[0] < 0.97 * c.t_ref[0] && c.t_cand[1] <= 1.03 * c.t_ref[1]));
                let agree = if c.correct { "agrees" } else { "DISAGREES" };
                let timing = if emu {
                    String::new()
                } else {
                    format!(
                        ", {:.3} vs {:.3} ms (2048 keys), {:.3} vs {:.3} ms (400 keys)",
                        c.t_cand[0], c.t_ref[0], c.t_cand[1], c.t_ref[1]
                    )
                };
                (use_it, format!("decode attention {agree}, max diff {}{timing}", java_e1(c.diff)))
            }
            Err(e) => (false, format!("decode attention failed ({e})")),
        };
        eprintln!("Metal decode attention: {} ({log})", if use_it { "on" } else { "off" });
        cache.insert(key.clone(), if use_it { "1" } else { "0" }.to_string());
        self.store_cache(&cache);
        self.decided.lock().unwrap_or_else(|p| p.into_inner()).insert(key, use_it);
        Ok(use_it)
    }

    fn check_decode_attention(
        &self,
        k: &mut MetalKernels,
        g: GqaDims,
        kv: KvDtype,
        attn_kernel: &str,
        attn_group: i32,
    ) -> Result<DecodeCheck> {
        let emu = k.metal.is_emulator();
        let (hd, heads, kv_heads) = (g.head_dim, g.heads, g.kv_heads);
        let (kv_dim, q_dim) = (g.kv_dim(), g.q_dim());
        let keys: i32 = if emu { 600 } else { 2048 };
        let mut rnd = JavaRandom::new(13);
        let q = k.scratch(q_dim as u64 * 4)?;
        let stride = row_stride(kv, kv_dim, kv_heads);
        let kc = k.scratch(keys as u64 * kv.row_bytes(kv_dim, kv_heads) as u64)?;
        let vc = k.scratch(keys as u64 * kv.row_bytes(kv_dim, kv_heads) as u64)?;
        fill(&mut rnd, &q, 1, KvDtype::F32, 1, q_dim);
        fill(&mut rnd, &kc, keys as usize, kv, kv_heads, kv_dim);
        fill(&mut rnd, &vc, keys as usize, kv, kv_heads, kv_dim);
        let rf = k.scratch(q_dim as u64 * 4)?;
        let cand = k.scratch(q_dim as u64 * 4)?;
        let scores = k.scratch(heads as u64 * keys as u64 * 4)?;
        let part = k.scratch(heads as u64 * FLASH_MAX_SPLITS as u64 * (hd as u64 + 2) * 4)?;
        let scale = (1.0 / (hd as f64).sqrt()) as f32;
        let mut t_ref = [0f64; 2];
        let mut t_cand = [0f64; 2];
        let mut max = 0f32;
        let mut diff = 0f32;
        for pass in 0..2 {
            // pass 0: the long context, 1: a short one (400 keys)
            let pos = if pass == 0 { keys - 1 } else { keys.min(if emu { 100 } else { 400 }) - 1 };
            let reps = if emu { 1 } else { 20 };
            let timed = if emu { 1 } else { 5 };
            t_ref[pass] = time(k, timed, &mut |k| {
                for _ in 0..reps {
                    k.attention(
                        attn_kernel, attn_group, &q, &kc, &vc, &rf, &scores, heads, kv_heads, hd, hd, pos, keys, scale, q_dim,
                        stride, stride, q_dim, 0, 0.0, 1, AttnExtra::NONE,
                    )?;
                }
                Ok(())
            })? / reps as f64;
            t_cand[pass] = time(k, timed, &mut |k| {
                for _ in 0..reps {
                    k.decode_attention(kv, &q, 0, &kc, &vc, &part, &cand, 0, heads, kv_heads, hd, pos, keys, scale, stride, 0, 0.0)?;
                }
                Ok(())
            })? / reps as f64;
            let a = rf.read_f32(0, q_dim as usize);
            let b = cand.read_f32(0, q_dim as usize);
            for (x, y) in a.iter().zip(&b) {
                max = jmax(max, x.abs());
                diff = if y.is_nan() { f32::INFINITY } else { jmax(diff, (x - y).abs()) };
            }
        }
        let correct = diff <= 1e-3f32 * max + 1e-5f32;
        Ok(DecodeCheck { correct, diff, t_cand, t_ref })
    }

    /// The flash prefill form and flash decoding (`MetalTuner.decide`). `recent` is the q4 recent window
    /// (`backend.kv-q4-recent`), part of the cache key of a q4 cache. Also sets `k.flash_prefill_kernel`.
    pub fn decide(
        &self,
        k: &mut MetalKernels,
        g: GqaDims,
        kv: KvDtype,
        attn_kernel: &str,
        attn_group: i32,
        recent: i32,
    ) -> Result<Decision> {
        let forced_prefill = self.cfg.flash_prefill;
        let forced_decode = self.cfg.flash_decode;
        let forced_form = self.cfg.flash_form;
        let prefill_fits = flash_prefill_fits(g.head_dim);
        if forced_prefill != Force::Auto && forced_decode != Force::Auto {
            k.flash_prefill_kernel = if forced_form == FlashForm::Fb { "attention_fb" } else { "attention_fa" }.to_string();
            return Ok(Decision {
                flash_prefill: forced_prefill == Force::On && prefill_fits,
                flash_decode: forced_decode == Force::On,
                note: "forced".into(),
            });
        }
        let key = cache_key(&format!(
            "{}|{}|hd{}|g{}|{}{}",
            k.metal.device_name(),
            k.metal.source_hash,
            g.head_dim,
            g.heads / g.kv_heads,
            kv_name(kv),
            if kv == KvDtype::Q4 { format!("r{recent}") } else { String::new() }
        ));
        let mut cache = self.load_cache();
        let (got, mut fb, note) = if let Some(c) = cache.get(&key).cloned() {
            ([c.contains("flashPrefill=1"), c.contains("flashDecode=1")], c.contains("fb=1"), format!("cached {c}"))
        } else {
            let emu = k.metal.is_emulator();
            let mut sb = String::new();
            let fa = if prefill_fits { self.check(k, g, kv, attn_kernel, attn_group, recent, true, "attention_fa", &mut sb)? } else { Verdict::NO };
            let fbr = if prefill_fits && kv != KvDtype::Q4 {
                self.check(k, g, kv, attn_kernel, attn_group, recent, true, "attention_fb", &mut sb)?
            } else {
                Verdict::NO
            };
            let decode = self.check(k, g, kv, attn_kernel, attn_group, recent, false, "", &mut sb)?;
            let got = [fa.use_it || fbr.use_it, decode.use_it];
            let fb = fbr.use_it && (!fa.use_it || emu || fbr.ms < fa.ms);
            cache.insert(
                key.clone(),
                format!("flashPrefill={},flashDecode={},fb={}", got[0] as u8, got[1] as u8, fb as u8),
            );
            self.store_cache(&cache);
            (got, fb, sb.trim().to_string())
        };
        if forced_form != FlashForm::Auto {
            fb = forced_form == FlashForm::Fb;
        }
        k.flash_prefill_kernel = if fb { "attention_fb" } else { "attention_fa" }.to_string();
        let prefill = if forced_prefill == Force::Auto { got[0] } else { forced_prefill == Force::On && prefill_fits };
        let decode = if forced_decode == Force::Auto { got[1] } else { forced_decode == Force::On };
        let note = if prefill { format!("{note} [{}]", k.flash_prefill_kernel) } else { note };
        Ok(Decision { flash_prefill: prefill, flash_decode: decode, note })
    }

    /// Runs one candidate against its reference (`MetalTuner.check`). `fa_kernel` names the flash prefill form
    /// (ignored for flash decoding). A kernel that fails to run is a verdict, not an error.
    #[allow(clippy::too_many_arguments)]
    fn check(
        &self,
        k: &mut MetalKernels,
        g: GqaDims,
        kv: KvDtype,
        attn_kernel: &str,
        attn_group: i32,
        recent: i32,
        prefill: bool,
        fa_kernel: &str,
        log: &mut String,
    ) -> Result<Verdict> {
        let emu = k.metal.is_emulator();
        let (hd, heads, kv_heads) = (g.head_dim, g.heads, g.kv_heads);
        let (kv_dim, q_dim) = (g.kv_dim(), g.q_dim());
        let keys: i32 = if emu { if prefill { 96 } else { 600 } } else { 2048 };
        let n: i32 = if prefill { if emu { 40 } else { 128 } } else { 1 };
        let pos = keys - n;
        let mut rnd = JavaRandom::new(11);
        let q = k.scratch(n as u64 * q_dim as u64 * 4)?;
        let stride = row_stride(kv, kv_dim, kv_heads);
        let kc = k.scratch(keys as u64 * kv.row_bytes(kv_dim, kv_heads) as u64)?;
        let vc = k.scratch(keys as u64 * kv.row_bytes(kv_dim, kv_heads) as u64)?;
        fill(&mut rnd, &q, 1, KvDtype::F32, 1, n * q_dim);
        fill(&mut rnd, &kc, keys as usize, kv, kv_heads, kv_dim);
        fill(&mut rnd, &vc, keys as usize, kv, kv_heads, kv_dim);
        let rf = k.scratch(n as u64 * q_dim as u64 * 4)?;
        let cand = k.scratch(n as u64 * q_dim as u64 * 4)?;
        let scores = k.scratch(n.min(crate::constants::ATT_TILE) as u64 * heads as u64 * keys as u64 * 4)?;
        let part = if prefill {
            None
        } else {
            Some(k.scratch(heads as u64 * k.cfg.flash_splits as u64 * (hd as u64 + 2) * 4)?)
        };
        let scale = (1.0 / (hd as f64).sqrt()) as f32;
        // q4 with a ring holding the latest positions, so that keys come from both
        let ring = if kv == KvDtype::Q4 {
            let r = recent.min(keys);
            if r > 0 {
                let cap = keys.min(r + n);
                let tags = k.scratch(cap as u64 * 4)?;
                let mut t = vec![0i32; cap as usize];
                for s in (keys - cap)..keys {
                    t[(s % cap) as usize] = s;
                }
                tags.write_i32(0, &t);
                let rk = k.scratch(cap as u64 * kv_dim as u64 * 2)?;
                let rv = k.scratch(cap as u64 * kv_dim as u64 * 2)?;
                fill(&mut rnd, &rk, cap as usize, KvDtype::F16, kv_heads, kv_dim);
                fill(&mut rnd, &rv, cap as usize, KvDtype::F16, kv_heads, kv_dim);
                Some(Q4Ring { k: rk, v: rv, tags, recent: r, cap })
            } else {
                None
            }
        } else {
            None
        };
        let what = if prefill { format!("flash prefill {fa_kernel}") } else { "flash decode".to_string() };
        let keep = k.flash_prefill_kernel.clone();
        if prefill {
            k.flash_prefill_kernel = fa_kernel.to_string();
        }
        let timed = if emu { 1 } else { 5 };
        let result = (|| -> Result<Verdict> {
            // the reference and the candidate of this shape
            let reference = |k: &mut MetalKernels| -> Result<()> {
                if kv == KvDtype::Q4 {
                    k.attention_q4(attn_kernel, &q, &kc, &vc, &rf, &scores, ring.as_ref(), heads, kv_heads, hd, pos, keys, scale, q_dim, stride, q_dim, 0, 0.0, n)
                } else {
                    k.attention(attn_kernel, attn_group, &q, &kc, &vc, &rf, &scores, heads, kv_heads, hd, hd, pos, keys, scale, q_dim, stride, stride, q_dim, 0, 0.0, n, AttnExtra::NONE)
                }
            };
            let candidate = |k: &mut MetalKernels| -> Result<()> {
                match (prefill, kv == KvDtype::Q4) {
                    (true, true) => k.flash_prefill_q4(hd, &q, &kc, &vc, &cand, ring.as_ref(), heads, kv_heads, pos, n, scale, q_dim, stride, q_dim, 0, 0.0),
                    (true, false) => k.flash_prefill(kv, hd, &q, &kc, &vc, &cand, heads, kv_heads, pos, n, scale, q_dim, stride, q_dim, 0, 0.0),
                    (false, true) => k.flash_attention_q4(&q, &kc, &vc, part.as_ref().expect("flash decode has parts"), &scores, &cand, ring.as_ref(), heads, kv_heads, hd, pos, keys, scale, q_dim, stride, 0, 0.0),
                    (false, false) => k.flash_attention(kv, &q, &kc, &vc, part.as_ref().expect("flash decode has parts"), &scores, &cand, heads, kv_heads, hd, pos, keys, scale, q_dim, stride, 0, 0.0),
                }
            };
            let t_ref = time(k, timed, &mut |k| reference(k))?;
            let t_cand = time(k, timed, &mut |k| candidate(k))?;
            let a = rf.read_f32(0, (n * q_dim) as usize);
            let b = cand.read_f32(0, (n * q_dim) as usize);
            let mut max = 0f32;
            let mut diff = 0f32;
            for (x, y) in a.iter().zip(&b) {
                max = jmax(max, x.abs());
                diff = if y.is_nan() { f32::INFINITY } else { jmax(diff, (x - y).abs()) };
            }
            let correct = diff <= 1e-3f32 * max + 1e-5f32;
            let faster = emu || t_cand < 0.95 * t_ref;
            let timing = if emu { " (emulator: no timing)".to_string() } else { format!(", {:.2} vs {:.2} ms", t_cand, t_ref) };
            log.push_str(&format!(
                " {what}: {}, max diff {}{timing};",
                if correct { "agrees" } else { "DISAGREES" },
                java_e1(diff)
            ));
            Ok(Verdict { use_it: correct && faster, ms: t_cand })
        })();
        k.flash_prefill_kernel = keep;
        match result {
            Ok(v) => Ok(v),
            // a kernel the device cannot compile or run (the Java RuntimeException path)
            Err(e) => {
                log.push_str(&format!(" {what}: failed ({e});"));
                Ok(Verdict::NO)
            }
        }
    }

    /// Threads per threadgroup for the single-token matmul of matrix `t` (64, 128 or 256), timed on the model's own
    /// matrix. The results are bit-identical (checked), so only speed decides. Emulator: the default. Cached per device,
    /// kernel source and matrix shape; `-Djllm.metal.decodeThreads` forces it.
    pub fn decode_threads(&self, k: &mut MetalKernels, t: &QTensor, buf: &Buffer) -> Result<i32> {
        if let Some(f) = self.cfg.decode_threads.filter(|f| matches!(f, 64 | 128 | 256)) {
            return Ok(f);
        }
        if k.metal.is_emulator() {
            return Ok(MM_THREADS);
        }
        let key = cache_key(&format!(
            "{}|{}|mv{:?}|{}x{}",
            k.metal.device_name(),
            k.metal.source_hash,
            t.qtype(),
            t.rows(),
            t.cols()
        ));
        let mut cache = self.load_cache();
        if let Some(v) = cache.get(&key).and_then(|c| c.parse::<i32>().ok()) {
            return Ok(v);
        }
        let rows = t.rows();
        let cols = t.cols();
        let mut rnd = JavaRandom::new(5);
        let x = k.scratch(cols as u64 * 4)?;
        fill(&mut rnd, &x, 1, KvDtype::F32, 1, cols as i32);
        let refb = k.scratch(rows as u64 * 4)?;
        let out = k.scratch(rows as u64 * 4)?;
        let mut best = MM_THREADS;
        let mut best_ms = f64::MAX;
        let mut log = String::new();
        let result = (|| -> Result<()> {
            for threads in [128, 64, 256] {
                // the default first: the reference for the comparison
                k.decode_threads = threads;
                let dst = if threads == MM_THREADS { refb } else { out };
                let ms = time(k, 5, &mut |k| {
                    for _ in 0..20 {
                        k.matmul(t, buf, &x, 0, &dst, 0, 1, false, None, 0.0, None)?;
                    }
                    Ok(())
                })?;
                let same = dst == refb || bytes_of(&dst, rows * 4) == bytes_of(&refb, rows * 4);
                log.push_str(&format!(" {threads}: {:.3} ms{};", ms / 20.0, if same { "" } else { " DIFFERS" }));
                if same && ms < 0.97 * best_ms {
                    best_ms = ms;
                    best = threads;
                }
            }
            Ok(())
        })();
        k.decode_threads = MM_THREADS;
        if let Err(e) = result {
            best = MM_THREADS;
            log.push_str(&format!(" failed ({e})"));
        }
        eprintln!("Metal decode matmul threadgroup: {best} threads ({})", log.trim());
        cache.insert(key, best.to_string());
        self.store_cache(&cache);
        Ok(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_replace_separators() {
        assert_eq!(cache_key("Apple M4 Pro|abc=d:e|hd64"), "Apple_M4_Pro|abc_d_e|hd64");
    }

    #[test]
    fn java_e1_format() {
        assert_eq!(java_e1(0.0), "0.0e+00");
        assert_eq!(java_e1(1.25e-7), "1.2e-07"); // Java 21: String.format("%.1e", 1.25e-7f)
        assert_eq!(java_e1(3.0e12), "3.0e+12");
    }

    #[test]
    fn force_parses_like_java() {
        assert_eq!(Force::parse("auto"), Force::Auto);
        assert_eq!(Force::parse("TRUE"), Force::On);
        assert_eq!(Force::parse("false"), Force::Off);
        assert_eq!(Force::parse("yes"), Force::Off); // Boolean.parseBoolean
        assert_eq!(FlashForm::parse("fb"), FlashForm::Fb);
        assert_eq!(FlashForm::parse("x"), FlashForm::Fa);
    }

    #[test]
    fn q8_fill_rounds_half_up_and_wraps_to_a_byte() {
        // Math.round(-0.5f * 127) = Math.round(-63.5) = -63; (byte) 0xC1
        let x = -0.5f32 * 127.0;
        let rounded = (x as f64 + 0.5).floor() as i64 as i32;
        assert_eq!(rounded, -63);
        assert_eq!(rounded as i8 as u8, 0xC1);
    }

    #[test]
    fn row_stride_is_elements_for_floats() {
        assert_eq!(row_stride(KvDtype::F32, 128, 2), 128);
        assert_eq!(row_stride(KvDtype::F16, 128, 2), 128);
        assert_eq!(row_stride(KvDtype::Q8, 128, 2), 128 + 8); // bytes: values then one f32 scale per head
    }

    #[test]
    fn established_matches_the_stub_it_replaces() {
        let d = Tuner::established();
        assert!(!d.decode_attention && !d.flash_decode && d.flash_prefill);
        assert_eq!(d.flash_prefill_kernel, "attention_fa");
    }
}
