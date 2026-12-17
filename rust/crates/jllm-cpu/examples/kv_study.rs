//! Port of `KvStudy.java`: the accuracy study of the quantized KV caches (docs/07 §7.13), sparse decode attention
//! (docs/27) and the needle-in-a-haystack / decode perplexity / decode speed checks.
//!
//! `kv_study accuracy|needle|decodeppl|decodespeed|sparsecheck model=<dir> backend=cpu|metal variants=f32,f16,q8,q4:0,q4:128 ...`
//! Runs on the flat and paged CPU caches (f32, f16, q8, q8r, q4:R, `base+p`, `base+sK[:sink[:window[:dense]]]`) through
//! `CpuModel`, and on the Metal backend (`MetalBackend`) when `backend=metal`. `decodespeed` and `needle share=true`
//! use the shared paged pool (`copy_state_from`); `sparsecheck` needs the Metal backend's sparse selection recording,
//! which is not wired in the Rust Metal backend (dense paged attention only).
#![allow(clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity)]
use jllm_base::Settings;
use jllm_cpu::cpu_backend::{CpuModel, CpuOptions};
use jllm_engine::loader::ModelLoader;
use jllm_engine::engine::Engine;
use jllm_kv::dtype;
use jllm_kv::dtype::KvDtype;
use jllm_kv::{KvPool, KvSparse};
use jllm_metal::{MetalBackend, MetalOptions, OpenOptions as MetalOpenOptions};
use jllm_model::backend::{Backend, Model};
use jllm_model::model_weights::ModelWeights;
use jllm_tokenizer::{Message, Tokenizer};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const PROMPTS: [&str; 3] = [
    "Write a Python function that merges overlapping intervals in a list of [start, end] pairs, with a docstring and three unit tests.",
    "Write an essay of about 300 words on how the printing press changed Europe.",
    "@DOC@\n\nSummarize the main points of the document above in one paragraph.",
];
const PROMPT_NAMES: [&str; 3] = ["code", "prose", "long document"];

struct JavaRandom {
    seed: u64,
}
impl JavaRandom {
    fn new(seed: i64) -> JavaRandom {
        JavaRandom { seed: (seed as u64) ^ 0x5DEECE66D }
    }
    fn next(&mut self, bits: u32) -> i32 {
        self.seed = (self.seed.wrapping_mul(0x5DEECE66D).wrapping_add(0xB)) & ((1u64 << 48) - 1);
        (self.seed >> (48 - bits)) as i32
    }
    #[allow(dead_code)]
    fn next_int(&mut self) -> i32 {
        self.next(32)
    }
    fn next_int_bound(&mut self, bound: i32) -> i32 {
        if bound <= 0 {
            return 0;
        }
        if bound & (bound - 1) == 0 {
            return ((bound as i64 * self.next(31) as i64) >> 31) as i32;
        }
        loop {
            let bits = self.next(31);
            let val = bits % bound;
            if bits.wrapping_sub(val).wrapping_add(bound - 1) >= 0 {
                return val;
            }
        }
    }
}

type R<T> = Result<T, String>;

struct Study<'a> {
    engine: &'a Engine,
    weights: Arc<ModelWeights>,
    tok: Arc<Tokenizer>,
    backend_name: String,
    lib: Option<String>,
    ctx: usize,
    batch: usize,
    vocab: usize,
    ban: HashSet<i32>,
    tail: usize,
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

impl<'a> Study<'a> {
    fn metal_open(&self) -> MetalOpenOptions {
        let mut o = MetalOpenOptions::default();
        if let Some(lib) = &self.lib {
            o.lib = Some(PathBuf::from(lib));
        }
        o
    }

    fn parse_sparse_mode(mode: &str) -> R<KvSparse> {
        if let Some(rest) = mode.strip_prefix('s') {
            let a: Vec<&str> = rest.split(':').collect();
            let blocks: i32 = a[0].parse().map_err(|_| format!("sparse blocks: {}", a[0]))?;
            let sink: i32 = a.get(1).map(|s| s.parse().map_err(|_| format!("sparse sink: {s}"))).transpose()?.unwrap_or(16);
            let window: i32 = a.get(2).map(|s| s.parse().map_err(|_| format!("sparse window: {s}"))).transpose()?.unwrap_or(256);
            let dense: i32 = a.get(3).map(|s| s.parse().map_err(|_| format!("sparse dense layers: {s}"))).transpose()?.unwrap_or(2);
            KvSparse::new(true, blocks, sink, window, dense).map_err(|e| e.to_string())
        } else {
            Ok(KvSparse::OFF)
        }
    }

    fn cpu_opts(&self, dt: KvDtype, int8: bool) -> CpuOptions {
        CpuOptions {
            ctx: self.ctx,
            max_batch: self.batch,
            threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
            kv_dtype: dt,
            int8,
            deterministic: false,
        }
    }

    fn cpu_pool(&self, dt: KvDtype, slots: usize, rot: bool) -> R<Arc<KvPool>> {
        CpuModel::new_kv_pool(&self.weights, self.ctx, slots, dt, 16, 0, rot)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| "the paged KV cache is not supported for this model / cache type".to_string())
    }

    /// A slot of `model` built while `sparse` is the process-wide `KvSparse` setting (the paged cache snapshots it
    /// when the slot is created), then restores the setting to OFF as Java's `openPaged` does in its `finally`.
    fn slot_with_sparse(model: &Arc<dyn Model>, sparse: KvSparse) -> R<Backend> {
        KvSparse::set(sparse);
        let r = Backend::new(model.clone()).map_err(|e| e.to_string());
        KvSparse::set(KvSparse::OFF);
        r
    }

    fn open(&self, variant: &str) -> R<Backend> {
        let plus: Vec<&str> = variant.split('+').collect();
        if plus.len() > 1 {
            return self.open_paged(plus[0], plus[1], 1);
        }
        let mut p = variant.split(':');
        let base = p.next().unwrap_or("");
        let rot = base == "q8r";
        let dt = KvDtype::parse(if rot { "q8" } else { base }).map_err(|e| e.to_string())?;
        dtype::set_q8_rotate(rot);
        if dt == KvDtype::Q4 {
            let recent = p.next().map(|s| s.parse::<i32>().map_err(|_| format!("q4 recent: {s}"))).transpose()?.unwrap_or(dtype::Q4_RECENT_DEFAULT);
            dtype::set_q4_recent(recent).map_err(|e| e.to_string())?;
        }
        if self.backend_name == "metal" {
            let mut mo = MetalOptions::new(self.ctx, self.batch, dt);
            mo.open = self.metal_open();
            let m = MetalBackend::new(self.weights.clone(), mo).map_err(|e| e.to_string())?;
            return Backend::new(Arc::new(m) as Arc<dyn Model>).map_err(|e| e.to_string());
        }
        let cpu = CpuModel::new(self.weights.clone(), self.cpu_opts(dt, false)).map_err(|e| e.to_string())?;
        Backend::new(Arc::new(cpu) as Arc<dyn Model>).map_err(|e| e.to_string())
    }

    fn open_paged(&self, base: &str, mode: &str, slots: usize) -> R<Backend> {
        let rot = base == "q8r";
        let dt = KvDtype::parse(if rot { "q8" } else { base }).map_err(|e| e.to_string())?;
        dtype::set_q8_rotate(rot);
        let sparse = Self::parse_sparse_mode(mode)?;
        if self.backend_name == "metal" {
            if sparse.enabled {
                return Err("Unsupported: sparse decode attention selection is not wired in the Rust Metal backend (dense paged attention only; CPU supports it)".to_string());
            }
            let open = self.metal_open();
            let pool = MetalBackend::new_kv_pool(&self.weights, self.ctx, slots, dt, 16, 0, &open, None)
                .map_err(|e| e.to_string())?
                .ok_or_else(|| "the paged KV cache is not supported for this model / cache type".to_string())?;
            let mut mo = MetalOptions::new(self.ctx, self.batch, dt);
            mo.open = open;
            mo.pool = Some(pool);
            let m = MetalBackend::new(self.weights.clone(), mo).map_err(|e| e.to_string())?;
            return Backend::new(Arc::new(m) as Arc<dyn Model>).map_err(|e| e.to_string());
        }
        KvSparse::set(sparse);
        let r = (|| -> R<Backend> {
            let pool = self.cpu_pool(dt, slots, rot)?;
            let cpu = CpuModel::new_with_pool(self.weights.clone(), self.cpu_opts(dt, false), Some(pool)).map_err(|e| e.to_string())?;
            let model: Arc<dyn Model> = Arc::new(cpu);
            let b = Backend::new(model.clone()).map_err(|e| e.to_string())?;
            Ok(b)
        })();
        KvSparse::set(KvSparse::OFF);
        r
    }

    fn prefill(&self, b: &mut Backend, prompt: &[i32], logits: &mut [f32]) -> R<()> {
        let toks: Vec<u32> = prompt.iter().map(|&x| x as u32).collect();
        let tail = self.tail.min(prompt.len().saturating_sub(1));
        let chunked = prompt.len() - tail;
        let maxb = b.max_batch();
        let mut off = 0usize;
        while off < chunked {
            let n = maxb.min(chunked - off);
            if off + n == prompt.len() {
                b.forward(&toks[off..off + n], off, Some(&mut *logits)).map_err(|e| e.to_string())?;
            } else {
                b.forward(&toks[off..off + n], off, None).map_err(|e| e.to_string())?;
            }
            off += n;
        }
        for i in chunked..prompt.len() {
            if i == prompt.len() - 1 {
                b.forward(&toks[i..i + 1], i, Some(&mut *logits)).map_err(|e| e.to_string())?;
            } else {
                b.forward(&toks[i..i + 1], i, None).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    fn chat(&self, user: &str) -> R<Vec<i32>> {
        let text = format!("{user} /no_think");
        self.engine
            .render_chat(&[Message::new("user", text)], false, None)
            .map_err(|e| e.to_string())
    }

    fn argmax_ban(&self, x: &[f32]) -> usize {
        let mut best = -1i64;
        for i in 0..x.len() {
            if !self.ban.contains(&(i as i32)) && (best < 0 || x[i] > x[best as usize]) {
                best = i as i64;
            }
        }
        best as usize
    }

    fn generate(&self, b: &mut Backend, prompt: &[i32], steps: usize, mut rec: Option<&mut [Vec<f32>]>) -> R<Vec<i32>> {
        let mut logits = vec![0f32; self.vocab];
        self.prefill(b, prompt, &mut logits)?;
        let mut out = vec![0i32; steps];
        for t in 0..steps {
            if let Some(r) = rec.as_deref_mut() {
                r[t] = logits.clone();
            }
            out[t] = self.argmax_ban(&logits) as i32;
            if t + 1 < steps {
                b.forward(&[out[t] as u32], prompt.len() + t, Some(&mut logits)).map_err(|e| e.to_string())?;
            }
        }
        Ok(out)
    }

    fn forced(&self, b: &mut Backend, prompt: &[i32], reference: &[i32], rec: &mut [Vec<f32>]) -> R<()> {
        let mut logits = vec![0f32; self.vocab];
        self.prefill(b, prompt, &mut logits)?;
        for t in 0..reference.len() {
            rec[t] = logits.clone();
            if t + 1 < reference.len() {
                b.forward(&[reference[t] as u32], prompt.len() + t, Some(&mut logits)).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    fn log_probs(&self, b: &mut Backend, text: &[i32]) -> R<Vec<f64>> {
        let mut lp = vec![0f64; text.len() - 1];
        let maxb = b.max_batch();
        let mut off = 0usize;
        while off < text.len() - 1 {
            let n = maxb.min(text.len() - 1 - off);
            let toks: Vec<u32> = text[off..off + n].iter().map(|&x| x as u32).collect();
            let mut out = vec![0f32; n * self.vocab];
            b.forward_all(&toks, off, &mut out, self.vocab).map_err(|e| e.to_string())?;
            for i in 0..n {
                lp[off + i] = self.log_softmax(&out, i * self.vocab, text[off + i + 1]);
            }
            off += n;
        }
        Ok(lp)
    }

    fn log_softmax(&self, x: &[f32], o: usize, target: i32) -> f64 {
        let mut max = f32::NEG_INFINITY;
        for i in 0..self.vocab {
            max = max.max(x[o + i]);
        }
        let mut sum = 0f64;
        for i in 0..self.vocab {
            sum += ((x[o + i] - max) as f64).exp();
        }
        (x[o + target as usize] - max) as f64 - sum.ln()
    }

    fn diff(&self, a: &[f32], b: &[f32]) -> [f64; 4] {
        let mut sum = 0f64;
        let mut mx = 0f64;
        let mut ma = f32::NEG_INFINITY;
        let mut mb = f32::NEG_INFINITY;
        for i in 0..self.vocab {
            let d = (a[i] - b[i]).abs() as f64;
            sum += d;
            mx = mx.max(d);
            ma = ma.max(a[i]);
            mb = mb.max(b[i]);
        }
        let mut za = 0f64;
        let mut zb = 0f64;
        for i in 0..self.vocab {
            za += ((a[i] - ma) as f64).exp();
            zb += ((b[i] - mb) as f64).exp();
        }
        let mut kl = 0f64;
        for i in 0..self.vocab {
            let pa = ((a[i] - ma) as f64).exp() / za;
            if pa > 1e-12 {
                kl += pa * ((a[i] - ma) as f64 - za.ln() - ((b[i] - mb) as f64 - zb.ln()));
            }
        }
        let top = self.top(a, 20);
        let mut ts = 0f64;
        for i in top {
            ts += (a[i] - b[i]).abs() as f64;
        }
        [sum / self.vocab as f64, ts / 20.0, mx, kl]
    }

    fn top(&self, x: &[f32], k: usize) -> Vec<usize> {
        let mut idx = vec![0usize; k];
        let mut val = vec![f32::NEG_INFINITY; k];
        for i in 0..x.len() {
            if x[i] > val[k - 1] {
                let mut j = k - 1;
                while j > 0 && val[j - 1] < x[i] {
                    val[j] = val[j - 1];
                    idx[j] = idx[j - 1];
                    j -= 1;
                }
                val[j] = x[i];
                idx[j] = i;
            }
        }
        idx
    }

    fn accuracy(&self, variants: &[String], steps: usize, text_file: Option<&String>, ppl_tokens: usize, doc_file: Option<&String>, doc_tokens: usize, only: &str) -> R<()> {
        let mut doc = match doc_file {
            Some(f) => std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?,
            None => String::new(),
        };
        let dtoks = self.tok.encode(&doc);
        if dtoks.len() > doc_tokens {
            doc = self.tok.decode(&dtoks[..doc_tokens]);
        }
        println!("\n| prompt | cache | first divergence | identical tokens | mean abs logit diff | top-20 mean abs diff | max abs logit diff | mean KL (nats) | teacher-forced arg max agreement |");
        println!("|---|---|---|---|---|---|---|---|---|");
        for pi in 0..PROMPTS.len() {
            if only == "none" {
                break;
            }
            if !only.is_empty() && !only.contains(&pi.to_string()) {
                continue;
            }
            if pi == 2 && doc_file.is_none() {
                continue;
            }
            let prompt = self.chat(&PROMPTS[pi].replace("@DOC@", &doc))?;
            let mut ref_logits = vec![vec![0f32; self.vocab]; steps];
            let reference = {
                let mut b = self.open("f16")?;
                self.generate(&mut b, &prompt, steps, Some(&mut ref_logits))?
            };
            let nshow = 40.min(reference.len());
            println!(
                "# {}: {} prompt tokens, reference f16: {}",
                PROMPT_NAMES[pi],
                prompt.len(),
                self.tok.decode(&reference[..nshow]).replace('\n', " ")
            );
            let mut rec = vec![vec![0f32; self.vocab]; steps];
            for v in variants {
                if v == "f16" {
                    continue;
                }
                let got = {
                    let mut b = self.open(v)?;
                    self.generate(&mut b, &prompt, steps, None)?
                };
                {
                    let mut b = self.open(v)?;
                    self.forced(&mut b, &prompt, &reference, &mut rec)?;
                }
                let mut first = steps;
                let mut same = 0usize;
                for t in 0..steps {
                    if got[t] == reference[t] {
                        same += 1;
                    } else if first == steps {
                        first = t;
                    }
                }
                let mut mean = 0f64;
                let mut top = 0f64;
                let mut max = 0f64;
                let mut kl = 0f64;
                let mut agree = 0usize;
                for t in 0..steps {
                    let d = self.diff(&ref_logits[t], &rec[t]);
                    mean += d[0];
                    top += d[1];
                    max = max.max(d[2]);
                    kl += d[3];
                    agree += (self.argmax_ban(&ref_logits[t]) == self.argmax_ban(&rec[t])) as usize;
                }
                println!(
                    "| {} | {} | {} | {:.1}% ({}/{}) | {:.4} | {:.4} | {:.3} | {:.5} | {:.1}% |",
                    PROMPT_NAMES[pi],
                    v,
                    if first == steps { format!("none in {steps}") } else { first.to_string() },
                    100.0 * same as f64 / steps as f64,
                    same,
                    steps,
                    mean / steps as f64,
                    top / steps as f64,
                    max,
                    kl / steps as f64,
                    100.0 * agree as f64 / steps as f64
                );
            }
        }
        if let Some(text_file) = text_file {
            let mut text = self.tok.encode(&std::fs::read_to_string(text_file).map_err(|e| format!("{text_file}: {e}"))?);
            text.truncate(ppl_tokens);
            let ref_lp = {
                let mut b = self.open("f16")?;
                self.log_probs(&mut b, &text)?
            };
            println!(
                "\n# perplexity-like check on {} tokens of {} (prefill chunks of {})",
                text.len(),
                text_file,
                self.batch
            );
            println!("| cache | mean log-prob | perplexity | mean log-prob difference vs f16 | mean abs per-token difference | largest per-token difference |");
            println!("|---|---|---|---|---|---|");
            let mut m = ref_lp.iter().sum::<f64>() / ref_lp.len() as f64;
            println!("| f16 | {:.4} | {:.4} | 0 | 0 | 0 |", m, (-m).exp());
            for v in variants {
                if v == "f16" {
                    continue;
                }
                let lp = {
                    let mut b = self.open(v)?;
                    self.log_probs(&mut b, &text)?
                };
                let mut dm = 0f64;
                let mut da = 0f64;
                let mut dx = 0f64;
                for i in 0..lp.len() {
                    let d = lp[i] - ref_lp[i];
                    dm += d;
                    da += d.abs();
                    dx = dx.max(d.abs());
                }
                m = lp.iter().sum::<f64>() / lp.len() as f64;
                println!(
                    "| {} | {:.4} | {:.4} | {:+.5} | {:.5} | {:.4} |",
                    v,
                    m,
                    (-m).exp(),
                    dm / lp.len() as f64,
                    da / lp.len() as f64,
                    dx
                );
            }
        }
        Ok(())
    }

    fn decode_ppl(&self, variants: &[String], len: usize, text_file: Option<&String>, tail_tokens: usize) -> R<()> {
        let text_file = text_file.ok_or("decodeppl needs text=<file>")?;
        let all = self.tok.encode(&std::fs::read_to_string(text_file).map_err(|e| format!("{text_file}: {e}"))?);
        if all.len() < len {
            return Err(format!("{text_file} has only {} tokens, {len} wanted", all.len()));
        }
        let text = &all[..len];
        let pre = len - tail_tokens;
        let mut reference: Vec<Vec<f32>> = vec![Vec::new(); tail_tokens];
        println!("\n# decode perplexity, context {len}, the last {tail_tokens} tokens scored one decode step at a time");
        println!("| cache | mean log-prob | perplexity | mean log-prob difference vs the first | mean abs logit difference | mean KL (nats) | arg max agreement |");
        println!("|---|---|---|---|---|---|---|");
        let mut ref_mean = 0f64;
        for (vi, v) in variants.iter().enumerate() {
            let mut logits = vec![0f32; self.vocab];
            let mut sum = 0f64;
            let mut d_abs = 0f64;
            let mut d_kl = 0f64;
            let mut agree = 0usize;
            {
                let mut b = self.open(v)?;
                let saved_tail = self.tail;
                let head: Vec<i32> = text[..pre].to_vec();
                let s = Study {
                    engine: self.engine,
                    weights: self.weights.clone(),
                    tok: self.tok.clone(),
                    backend_name: self.backend_name.clone(),
                    lib: self.lib.clone(),
                    ctx: self.ctx,
                    batch: self.batch,
                    vocab: self.vocab,
                    ban: self.ban.clone(),
                    tail: 0,
                };
                s.prefill(&mut b, &head, &mut logits)?;
                let _ = saved_tail;
                for t in 0..tail_tokens {
                    sum += self.log_softmax(&logits, 0, text[pre + t]);
                    if vi == 0 {
                        reference[t] = logits.clone();
                    } else {
                        let d = self.diff(&reference[t], &logits);
                        d_abs += d[0];
                        d_kl += d[3];
                        agree += (self.argmax_ban(&reference[t]) == self.argmax_ban(&logits)) as usize;
                    }
                    if t + 1 < tail_tokens {
                        b.forward(&[text[pre + t] as u32], pre + t, Some(&mut logits)).map_err(|e| e.to_string())?;
                    }
                }
            }
            let mean = sum / tail_tokens as f64;
            if vi == 0 {
                ref_mean = mean;
                println!("| {v} | {mean:.4} | {:.4} | reference | | | |", (-mean).exp());
            } else {
                println!(
                    "| {v} | {mean:.4} | {:.4} | {:+.5} | {:.5} | {:.5} | {:.1}% |",
                    (-mean).exp(),
                    mean - ref_mean,
                    d_abs / tail_tokens as f64,
                    d_kl / tail_tokens as f64,
                    100.0 * agree as f64 / tail_tokens as f64
                );
            }
        }
        Ok(())
    }

    fn filler(&self, r: &mut JavaRandom, sentences: usize) -> String {
        const ADJ: [&str; 10] = ["quiet", "old", "bright", "heavy", "narrow", "green", "distant", "cold", "wooden", "busy"];
        const NOUN: [&str; 12] = ["harbor", "library", "garden", "bridge", "market", "tower", "valley", "workshop", "station", "orchard", "lighthouse", "bakery"];
        const VERB: [&str; 8] = ["stayed open", "was repainted", "stood empty", "was visited", "was measured", "was forgotten", "was cleaned", "kept its secret"];
        const WHEN: [&str; 6] = ["until spring", "through the winter", "after the storm", "before the festival", "all of last year", "for three long days"];
        let mut sb = String::new();
        for _ in 0..sentences {
            sb.push_str(&format!(
                "Note {}: the {} {} {} {}.\n",
                r.next_int_bound(100000),
                ADJ[r.next_int_bound(ADJ.len() as i32) as usize],
                NOUN[r.next_int_bound(NOUN.len() as i32) as usize],
                VERB[r.next_int_bound(VERB.len() as i32) as usize],
                WHEN[r.next_int_bound(WHEN.len() as i32) as usize]
            ));
        }
        sb
    }

    fn haystacks(&self, r0: &mut JavaRandom, per: usize, len: usize, trials: usize, depths: usize) -> R<(Vec<Vec<i32>>, Vec<String>, Vec<usize>)> {
        let mut prompts = Vec::new();
        let mut keys = Vec::new();
        let mut depth_idx = Vec::new();
        for d in 0..depths {
            for t in 0..trials {
                let key = format!("{}", 10000 + r0.next_int_bound(90000));
                let depth = if depths == 1 { 0.5 } else { d as f64 / (depths - 1) as f64 };
                let sentences = ((len.saturating_sub(120)) / per.max(1)).max(10);
                let at = (depth * sentences as f64) as usize;
                let mut fr = JavaRandom::new((1000 + len + d * 31 + t) as i64);
                let text = format!(
                    "{}The pass key is {key}. Remember it. {key} is the pass key.\n{}",
                    self.filler(&mut fr, at),
                    self.filler(&mut fr, sentences - at)
                );
                let p = self.chat(&format!("{text}\nWhat is the pass key mentioned in the text above? Answer with only the number."))?;
                prompts.push(p);
                keys.push(key);
                depth_idx.push(d);
            }
        }
        Ok((prompts, keys, depth_idx))
    }

    fn needle(&self, variants: &[String], lens: &[usize], trials: usize, depths: usize) -> R<()> {
        println!("\n| context (tokens) | cache | found the key | by depth (start .. end) |");
        println!("|---|---|---|---|");
        let mut r0 = JavaRandom::new(7);
        let per = self.tok.encode(&self.filler(&mut JavaRandom::new(1), 200)).len() / 200;
        for &len in lens {
            let (prompts, keys, depth_idx) = self.haystacks(&mut r0, per, len, trials, depths)?;
            for v in variants {
                let mut found = 0usize;
                let mut by_depth = vec![0usize; depths];
                let mut prompt_len = 0usize;
                {
                    let mut b = self.open(v)?;
                    for i in 0..prompts.len() {
                        let p = &prompts[i];
                        prompt_len = p.len();
                        if p.len() + 24 > self.ctx {
                            return Err(format!("prompt of {} tokens does not fit ctx {}", p.len(), self.ctx));
                        }
                        let t0 = Instant::now();
                        let out = self.generate(&mut b, p, 14, None)?;
                        let ans = self.tok.decode(&out);
                        let ok = ans.contains(&keys[i]);
                        println!(
                            "# {} len {} trial {} (depth {}): {} in {:.1} s",
                            v,
                            len,
                            i,
                            depth_idx[i],
                            if ok { "found" } else { "missed" },
                            t0.elapsed().as_secs_f64()
                        );
                        if ok {
                            found += 1;
                            by_depth[depth_idx[i]] += 1;
                        }
                    }
                }
                let bd: Vec<String> = by_depth.iter().map(|c| format!("{c}/{trials}")).collect();
                println!("| {len} ({prompt_len}) | {v} | {found}/{} | {} |", prompts.len(), bd.join(" / "));
            }
        }
        Ok(())
    }

    fn shared_variants<'v>(&self, variants: &'v [String], what: &str) -> R<(&'v str, Vec<KvSparse>, i32)> {
        let base = variants[0].split('+').next().unwrap_or("");
        let mut modes = Vec::with_capacity(variants.len());
        let mut dense = i32::MAX;
        for v in variants {
            let plus: Vec<&str> = v.split('+').collect();
            if plus.len() != 2 || plus[0] != base {
                return Err(format!("{what} needs paged variants of one cache type, such as f16+p,f16+s64: {v}"));
            }
            let m = Self::parse_sparse_mode(plus[1])?;
            if m.enabled {
                dense = dense.min(m.dense_layers);
            }
            modes.push(m);
        }
        Ok((base, modes, dense))
    }

    fn needle_shared(&self, variants: &[String], lens: &[usize], trials: usize, depths: usize, check: bool) -> R<()> {
        let (base, modes, dense) = self.shared_variants(variants, "share=true")?;
        // the prefilling backend keeps the summaries of every layer a variant selects in; its chunks attend densely
        let writer = KvSparse::new(true, 64, 16, 256, if dense == i32::MAX { 0 } else { dense }).map_err(|e| e.to_string())?;
        let rot = base == "q8r";
        let dt = KvDtype::parse(if rot { "q8" } else { base }).map_err(|e| e.to_string())?;
        dtype::set_q8_rotate(rot);
        println!("\n| context (tokens) | cache | found the key | by depth (start .. end) |");
        println!("|---|---|---|---|");
        let mut r0 = JavaRandom::new(7);
        let per = self.tok.encode(&self.filler(&mut JavaRandom::new(1), 200)).len() / 200;
        for &len in lens {
            let (prompts, keys, depth_idx) = self.haystacks(&mut r0, per, len, trials, depths)?;
            let mut found = vec![0usize; variants.len()];
            let mut by_depth = vec![vec![0usize; depths]; variants.len()];
            let mut prompt_len = 0usize;
            for i in 0..prompts.len() {
                let p = &prompts[i];
                prompt_len = p.len();
                if p.len() + 24 > self.ctx {
                    return Err(format!("prompt of {} tokens does not fit ctx {}", p.len(), self.ctx));
                }
                let toks: Vec<u32> = p.iter().map(|&x| x as u32).collect();
                KvSparse::set(writer);
                let pool = match self.cpu_pool(dt, 2, rot) {
                    Ok(pool) => pool,
                    Err(e) => {
                        KvSparse::set(KvSparse::OFF);
                        return Err(e);
                    }
                };
                KvSparse::set(KvSparse::OFF);
                let cpu = CpuModel::new_with_pool(self.weights.clone(), self.cpu_opts(dt, false), Some(pool)).map_err(|e| e.to_string())?;
                let model: Arc<dyn Model> = Arc::new(cpu);
                let mut pre = Self::slot_with_sparse(&model, KvSparse::OFF)?;
                let batch = pre.max_batch();
                let prefix = (p.len().saturating_sub(1) / batch) * batch;
                let pre_t0 = Instant::now();
                for off in (0..prefix).step_by(batch) {
                    pre.forward(&toks[off..off + batch], off, None).map_err(|e| e.to_string())?;
                }
                let pre_s = pre_t0.elapsed().as_secs_f64();
                for v in 0..variants.len() {
                    let t1 = Instant::now();
                    let mut b = Self::slot_with_sparse(&model, modes[v])?;
                    b.copy_state_from(&pre, prefix).map_err(|e| e.to_string())?;
                    let mut logits = vec![0f32; self.vocab];
                    for off in (prefix..p.len()).step_by(batch) {
                        let n = batch.min(p.len() - off);
                        let last = off + n == p.len();
                        b.forward(&toks[off..off + n], off, if last { Some(&mut logits) } else { None })
                            .map_err(|e| e.to_string())?;
                    }
                    let mut out = vec![0i32; 14];
                    for t in 0..out.len() {
                        out[t] = self.argmax_ban(&logits) as i32;
                        if t + 1 < out.len() {
                            b.forward(&[out[t] as u32], p.len() + t, Some(&mut logits)).map_err(|e| e.to_string())?;
                        }
                    }
                    let ans = self.tok.decode(&out);
                    let ok = ans.contains(&keys[i]);
                    if check && i == 0 {
                        let mut alone = self.open(&variants[v])?;
                        let reference = self.generate(&mut alone, p, 14, None)?;
                        println!(
                            "# check {}: shared prefill {}",
                            variants[v],
                            if reference == out {
                                "== a run of its own".to_string()
                            } else {
                                format!("DIFFERS from a run of its own: {}", self.tok.decode(&reference))
                            }
                        );
                    }
                    println!(
                        "# {} len {} trial {} (depth {}, key {}): {} in {:.1} s (shared prefill of {} tokens {:.1} s): {}",
                        variants[v],
                        len,
                        i,
                        depth_idx[i],
                        keys[i],
                        if ok { "found" } else { "missed" },
                        t1.elapsed().as_secs_f64(),
                        prefix,
                        pre_s,
                        ans.trim().replace('\n', " ")
                    );
                    if ok {
                        found[v] += 1;
                        by_depth[v][depth_idx[i]] += 1;
                    }
                }
            }
            for v in 0..variants.len() {
                let bd: Vec<String> = by_depth[v].iter().map(|c| format!("{c}/{trials}")).collect();
                println!("| {len} ({prompt_len}) | {} | {}/{} | {} |", variants[v], found[v], prompts.len(), bd.join(" / "));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn decode_speed(&self, variants: &[String], lens: &[usize], steps: usize, warm: usize, rounds: usize, int8: bool) -> R<()> {
        let (base, modes, dense) = self.shared_variants(variants, "decodespeed")?;
        let writer = KvSparse::new(true, 64, 16, 256, if dense == i32::MAX { 0 } else { dense }).map_err(|e| e.to_string())?;
        let rot = base == "q8r";
        let dt = KvDtype::parse(if rot { "q8" } else { base }).map_err(|e| e.to_string())?;
        dtype::set_q8_rotate(rot);
        let per = self.tok.encode(&self.filler(&mut JavaRandom::new(1), 200)).len() / 200;
        let feed = self.tok.encode(&self.filler(&mut JavaRandom::new(3), 4 * (warm + steps) / per.max(1) + 4));
        if feed.len() < warm + steps {
            return Err(format!("filler of {} tokens for {} steps", feed.len(), warm + steps));
        }
        println!(
            "\n| context (tokens) | cache | decode tok/s (median of {}, {} activations) | ms per step |",
            rounds,
            if int8 { "int8" } else { "float" }
        );
        println!("|---|---|---|---|");
        for &len in lens {
            let mut r0 = JavaRandom::new(7);
            let (mut prompts, _keys, _depths) = self.haystacks(&mut r0, per, len, 1, 1)?;
            let p = prompts.pop().ok_or("no haystack")?;
            if p.len() + warm + steps + 1 > self.ctx {
                return Err(format!("prompt of {} tokens and {} steps do not fit ctx {}", p.len(), warm + steps, self.ctx));
            }
            let toks: Vec<u32> = p.iter().map(|&x| x as u32).collect();
            let mut tps = vec![vec![0f64; rounds]; variants.len()];
            KvSparse::set(writer);
            let pool = match self.cpu_pool(dt, 2, rot) {
                Ok(pool) => pool,
                Err(e) => {
                    KvSparse::set(KvSparse::OFF);
                    return Err(e);
                }
            };
            KvSparse::set(KvSparse::OFF);
            let pre_cpu = CpuModel::new_with_pool(self.weights.clone(), self.cpu_opts(dt, false), Some(pool.clone())).map_err(|e| e.to_string())?;
            let pre_model: Arc<dyn Model> = Arc::new(pre_cpu);
            // Direct model/slot calls (not Backend::copy_state_from, which requires the same Arc): Java's
            // copyStateFrom checks the ModelWeights identity, as DenseModel::copy_state_from does; the prefilling
            // model and a variant model may differ in `int8` flag.
            let mut pre_slot = {
                KvSparse::set(KvSparse::OFF);
                let r = pre_model.new_slot().map_err(|e| e.to_string());
                r?
            };
            let batch = pre_model.max_batch();
            let prefix = (p.len().saturating_sub(1) / batch) * batch;
            let t0 = Instant::now();
            for off in (0..prefix).step_by(batch) {
                pre_model.forward(&mut *pre_slot, &toks[off..off + batch], off, None).map_err(|e| e.to_string())?;
            }
            println!("# len {len}: prompt {} tokens, shared prefill of {prefix} in {:.1} s", p.len(), t0.elapsed().as_secs_f64());
            let mut logits = vec![0f32; self.vocab];
            for r in 0..rounds {
                for (v, mode) in modes.iter().enumerate() {
                    let cpu = CpuModel::new_with_pool(self.weights.clone(), self.cpu_opts(dt, int8), Some(pool.clone())).map_err(|e| e.to_string())?;
                    let vm: Arc<dyn Model> = Arc::new(cpu);
                    let mut slot = {
                        KvSparse::set(*mode);
                        let r = vm.new_slot().map_err(|e| e.to_string());
                        KvSparse::set(KvSparse::OFF);
                        r?
                    };
                    vm.copy_state_from(&mut *slot, &*pre_slot, prefix).map_err(|e| e.to_string())?;
                    for off in (prefix..p.len()).step_by(batch) {
                        let n = batch.min(p.len() - off);
                        vm.forward(&mut *slot, &toks[off..off + n], off, None).map_err(|e| e.to_string())?;
                    }
                    let mut t1: Option<Instant> = None;
                    for t in 0..warm + steps {
                        if t == warm {
                            t1 = Some(Instant::now());
                        }
                        vm.forward(&mut *slot, &[feed[t] as u32], p.len() + t, Some(&mut logits)).map_err(|e| e.to_string())?;
                    }
                    let secs = t1.expect("warm <= steps").elapsed().as_secs_f64();
                    tps[v][r] = steps as f64 / secs.max(1e-9);
                    println!("# {} len {} round {}: {:.2} tok/s", variants[v], len, r, tps[v][r]);
                }
            }
            for v in 0..variants.len() {
                let mut x = tps[v].clone();
                x.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let med = x[x.len() / 2];
                println!("| {len} ({}) | {} | {:.2} | {:.1} |", p.len(), variants[v], med, 1000.0 / med.max(1e-9));
            }
        }
        Ok(())
    }

    fn sparse_check(&self, _text: Option<&String>, _len: usize, _v: &str) -> R<()> {
        Err("Unsupported: sparsecheck compares CPU and Metal sparse decode attention with recordSparseSelection; the Rust Metal backend records no sparse selection (dense paged attention only)".to_string())
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("kv_study: {e}");
        std::process::exit(1);
    }
}

fn run() -> R<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 2 {
        return Err("usage: kv_study accuracy|needle|decodeppl|decodespeed|sparsecheck model=<dir> ...".to_string());
    }
    let mode = a[0].clone();
    let mut o: HashMap<String, String> = HashMap::new();
    for x in &a[1..] {
        if let Some((k, v)) = x.split_once('=') {
            o.insert(k.to_string(), v.to_string());
        }
    }
    let get = |k: &str, def: &str| o.get(k).cloned().unwrap_or_else(|| def.to_string());
    let dir = Path::new(&get("model", "models/Qwen_Qwen3-0.6B")).to_path_buf();
    let backend = get("backend", "cpu");
    let ctx: usize = get("ctx", "8192").parse().map_err(|_| "ctx")?;
    let batch: usize = get("batch", "64").parse().map_err(|_| "batch")?;
    let variants: Vec<String> = get("variants", "f32,f16,q8,q4:0,q4:128").split(',').map(|s| s.to_string()).collect();
    let parent = std::path::absolute(&dir).map_err(|e| e.to_string())?.parent().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
    let st_args = [
        "--backend".to_string(),
        backend.clone(),
        "--model.dir".to_string(),
        parent,
        "--backend.ctx".to_string(),
        "256".to_string(),
        "--engine.speculative".to_string(),
        "off".to_string(),
        "--engine.batch-decode".to_string(),
        "false".to_string(),
        "--backend.kv-dtype".to_string(),
        "f16".to_string(),
        "--backend.cpu.int8-activations".to_string(),
        "false".to_string(),
    ];
    let s = Settings::load(&st_args).map_err(|e| e.to_string())?;
    let model_file = dir.file_name().map(|s| s.to_string_lossy().replace('_', "/")).unwrap_or_default();
    println!("# KvStudy {mode} backend={backend} rotate={} ctx={ctx} model={}", dtype::q8_rotate(), dir.file_name().map(|x| x.to_string_lossy()).unwrap_or_default());
    let hub = ModelLoader::hub(&s).map_err(|e| e.to_string())?;
    let l = ModelLoader::load_slots(&s, &hub, &model_file, 1).map_err(|e| e.to_string())?;
    let engine = l.engine();
    let study = Study {
        engine,
        weights: l.weights().clone(),
        tok: engine.tokenizer().clone(),
        backend_name: backend.clone(),
        lib: o.get("lib").cloned(),
        ctx,
        batch,
        vocab: l.weights().arch.core().vocab_size,
        ban: engine.stop_token_ids().iter().copied().collect(),
        tail: if mode == "needle" { get("tail", "0").parse().unwrap_or(0) } else { 0 },
    };
    match mode.as_str() {
        "sparsecheck" => {
            let text = o.get("text").cloned();
            let len = get("len", "3000").parse().map_err(|_| "len")?;
            study.sparse_check(text.as_ref(), len, &variants[0])
        }
        "decodeppl" => {
            let lens = get("lens", "8192");
            let tail: usize = get("tail", "512").parse().map_err(|_| "tail")?;
            let text = o.get("text").cloned();
            for len in lens.split(',') {
                let len: usize = len.parse().map_err(|_| "lens")?;
                study.decode_ppl(&variants, len, text.as_ref(), tail)?;
            }
            Ok(())
        }
        "decodespeed" => {
            let lens: Vec<usize> = get("lens", "8192").split(',').map(|s| s.parse::<usize>().map_err(|_| "lens")).collect::<Result<_, _>>()?;
            let steps: usize = get("steps", "64").parse().map_err(|_| "steps")?;
            let warm: usize = get("warm", "8").parse().map_err(|_| "warm")?;
            let rounds: usize = get("rounds", "3").parse().map_err(|_| "rounds")?;
            let int8 = get("int8", "false").eq_ignore_ascii_case("true");
            study.decode_speed(&variants, &lens, steps, warm, rounds, int8)
        }
        "accuracy" => {
            let steps: usize = get("steps", "300").parse().map_err(|_| "steps")?;
            let ppl: usize = get("ppl", "2048").parse().map_err(|_| "ppl")?;
            let doc_tokens: usize = get("doctokens", "3000").parse().map_err(|_| "doctokens")?;
            let text = o.get("text").cloned();
            let doc = o.get("doc").cloned();
            let only = get("only", "");
            study.accuracy(&variants, steps, text.as_ref(), ppl, doc.as_ref(), doc_tokens, &only)
        }
        _ => {
            let lens: Vec<usize> = get("lens", "4096,8192").split(',').map(|s| s.parse::<usize>().map_err(|_| "lens")).collect::<Result<_, _>>()?;
            let trials: usize = get("trials", "3").parse().map_err(|_| "trials")?;
            let depths: usize = get("depths", "3").parse().map_err(|_| "depths")?;
            if get("share", "false").eq_ignore_ascii_case("true") {
                let check = get("check", "false").eq_ignore_ascii_case("true");
                study.needle_shared(&variants, &lens, trials, depths, check)
            } else {
                study.needle(&variants, &lens, trials, depths)
            }
        }
    }
}

// Avoid unused warning for median helper when not used in some modes.
#[allow(dead_code)]
fn _keep_median() -> f64 {
    median(vec![0.0])
}
