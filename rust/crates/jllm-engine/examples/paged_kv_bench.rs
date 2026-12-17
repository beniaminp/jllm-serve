//! Port of `PagedKvBench.java`: measures the paged KV cache against the flat one on a real model (docs/24 §24.9).
//!
//! `paged_kv_bench <model dir> [setting value ...]` (`-Dbench.only=...` is `JLLM_BENCH_ONLY=...` here).
//! 1. memory: N conversations sharing a 4096-token system prompt (slots = N, ctx 8192)
//! 2. TTFT: a conversation resent after another one took its slot
//! 3. speed: prefill and decode tok/s of one conversation (2000-token prompt, 64 generated), median of 5
use jllm_base::Settings;
use jllm_cpu::kv::{HeadShape, KvCache};
use jllm_engine::engine::Decoding;
use jllm_engine::loader::ModelLoader;
use jllm_engine::sampling::SamplingParams;
use jllm_engine::engine::{Completion, Engine};
use jllm_kv::KvDtype;
use jllm_model::attention::Attention;
use std::path::Path;

const SYSTEM: usize = 4096;
const CTX: usize = 8192;

fn text(e: &Engine, mut from: usize, n: usize) -> Vec<i32> {
    let mut sb = String::new();
    while sb.len() < n * 7 {
        sb.push_str(&format!("entry {from} of the list, "));
        from += 1;
    }
    let mut ids = e.tokenizer().encode(&sb);
    ids.truncate(n);
    ids
}

fn concat(a: &[i32], b: &[i32]) -> Vec<i32> {
    let mut r = Vec::with_capacity(a.len() + b.len());
    r.extend_from_slice(a);
    r.extend_from_slice(b);
    r
}

fn greedy16() -> SamplingParams {
    SamplingParams::new(0.0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, 1, 16, vec![]).unwrap()
}

fn paced_ctx(e: &Engine, prompt: &[i32], p: &SamplingParams) -> Result<Completion, String> {
    Ok(e.generate_choices(prompt, p, &Decoding::none(), 1, None, &|| false)
        .map_err(|e| e.to_string())?
        .into_iter()
        .next()
        .expect("completion"))
}

fn base(dir: &Path, paged: bool, extra: &[String]) -> Vec<String> {
    let parent = std::path::absolute(dir)
        .map_err(|e| e.to_string())
        .unwrap_or_else(|_| dir.to_path_buf())
        .parent()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut a = vec![
        "--model.dir".to_string(),
        parent,
        "--backend.ctx".to_string(),
        CTX.to_string(),
        "--engine.speculative".to_string(),
        "off".to_string(),
        "--backend.kv-paged".to_string(),
        paged.to_string(),
    ];
    a.extend(extra.iter().cloned());
    a
}

struct Loaded {
    _l: jllm_engine::loader::Loaded,
    extras: Vec<Engine>,
}

fn load(dir: &Path, paged: bool, slots: usize, extra: &[String]) -> Result<Loaded, String> {
    let a = base(dir, paged, extra);
    let st = Settings::load(&a).map_err(|e| e.to_string())?;
    let hub = ModelLoader::hub(&st).map_err(|e| e.to_string())?;
    let name = dir.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let l = ModelLoader::load_slots(&st, &hub, &name, slots as i32).map_err(|e| e.to_string())?;
    let mut extras = Vec::new();
    for _ in 1..slots {
        extras.push(ModelLoader::extra_engine(&st, &l).map_err(|e| e.to_string())?);
    }
    Ok(Loaded { _l: l, extras })
}

impl Loaded {
    fn engine(&self) -> &Engine {
        self._l.engine()
    }
    fn all(&self) -> Vec<&Engine> {
        let mut v = vec![self._l.engine()];
        for e in &self.extras {
            v.push(e);
        }
        v
    }
}

fn memory(dir: &Path, extra: &[String], dt: KvDtype) -> Result<(), String> {
    println!("\n| conversations | flat slots, allocated (MB) | flat, positions in use (MB) | paged pool (MB) | paged / flat in use | prefill of the n-th (ms) |");
    println!("|---|---|---|---|---|---|");
    for n in [1usize, 2, 4, 8] {
        let l = load(dir, true, n, extra)?;
        let engines = l.all();
        let system = text(engines[0], 0, SYSTEM);
        let mut last_prefill = 0f64;
        let mut used = 0usize;
        let greedy = greedy16();
        for i in 0..n {
            let prompt = concat(&system, &text(engines[0], 100_000 * (i + 1), 64));
            let r = paced_ctx(engines[i], &prompt, &greedy)?;
            last_prefill = r.stats.prefill_ms;
            used += prompt.len() + r.tokens.len();
        }
        let pool = engines[0]
            .with_backend(|b| b.kv_sequence().and_then(|s| s.as_paged()).map(|s| s.pool().clone()))
            .map_err(|e| e.to_string())?;
        let paged = pool.map_or(0.0, |p| p.stats().resident_bytes as f64 / 1e6);
        let dec = l._l.weights().decoder().map_err(|e| e.to_string())?;
        let g = match dec.attention() {
            Attention::Gqa(g) => g,
            _ => return Err("PagedKvBench needs grouped-query attention".to_string()),
        };
        let shape = HeadShape::new(g.heads, g.kv_heads, g.head_dim);
        let per_pos = KvCache::bytes(dt, dec.core.layers, &shape, 1);
        let alloc = n as f64 * KvCache::bytes(dt, dec.core.layers, &shape, CTX) as f64 / 1e6;
        let in_use = used as f64 * per_pos as f64 / 1e6;
        println!(
            "| {n} | {alloc:.0} | {in_use:.0} | {paged:.0} | {:.2} | {last_prefill:.0} |",
            if in_use > 0.0 { paged / in_use } else { 0.0 }
        );
        for e in &l.extras {
            e.close();
        }
    }
    Ok(())
}

fn ttft(dir: &Path, extra: &[String]) -> Result<(), String> {
    println!("\n| resent conversation (4 160 tokens) | prefill before the first token (ms) | tokens reused |");
    println!("|---|---|---|");
    for paged in [false, true] {
        let l = load(dir, paged, 2, extra)?;
        let e0 = l.engine();
        let e1 = &l.extras[0];
        let greedy = greedy16();
        let system = text(e0, 0, SYSTEM);
        let a = concat(&system, &text(e0, 200_000, 64));
        let other = text(e0, 900_000, SYSTEM + 64);
        paced_ctx(e0, &a, &greedy)?;
        let same = paced_ctx(e0, &concat(&a, &text(e0, 7, 8)), &greedy)?;
        paced_ctx(e0, &other, &greedy)?;
        let back = paced_ctx(e1, &a, &greedy)?;
        let label = if paged { "paged" } else { "flat" };
        println!(
            "| {label}: next turn in the same slot | {:.0} | {} |",
            same.stats.prefill_ms, same.stats.cached_tokens
        );
        println!(
            "| {label}: resent after its slot was taken | {:.0} | {} |",
            back.stats.prefill_ms, back.stats.cached_tokens
        );
        for e in &l.extras {
            e.close();
        }
    }
    Ok(())
}

fn speed(dir: &Path, extra: &[String]) -> Result<(), String> {
    println!("\n| KV cache | prefill tok/s | decode tok/s |");
    println!("|---|---|---|");
    let gen_p = SamplingParams::new(0.0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, 1, 64, vec![]).unwrap();
    let flat = load(dir, false, 1, extra)?;
    let paged = load(dir, true, 1, extra)?;
    let es = [flat.engine(), paged.engine()];
    let rounds = 5usize;
    let mut pre = [[0f64; 5]; 2];
    let mut dec = [[0f64; 5]; 2];
    let greedy = greedy16();
    for e in es {
        paced_ctx(e, &text(e, 5, 300), &greedy)?;
    }
    for r in 0..rounds {
        for (k, e) in es.iter().enumerate() {
            let prompt = text(e, 1000 * (r + 3), 2000);
            let res = paced_ctx(e, &prompt, &gen_p)?;
            pre[k][r] = prompt.len() as f64 / (res.stats.prefill_ms / 1000.0);
            dec[k][r] = res.stats.tok_per_sec();
        }
    }
    for k in 0..2 {
        let mut p = pre[k].to_vec();
        let mut d = dec[k].to_vec();
        p.sort_by(|a, b| a.partial_cmp(b).unwrap());
        d.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("| {} | {:.0} | {:.1} |", if k == 0 { "flat" } else { "paged" }, p[rounds / 2], d[rounds / 2]);
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("paged_kv_bench: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = Path::new(args.first().ok_or("usage: paged_kv_bench <model dir> [settings...]")?).to_path_buf();
    let extra: Vec<String> = args[1..].to_vec();
    let mut dt = KvDtype::F32;
    let mut i = 0;
    while i + 1 < extra.len() {
        if extra[i] == "--backend.kv-dtype" {
            dt = KvDtype::parse(&extra[i + 1]).map_err(|e| e.to_string())?;
        }
        i += 1;
    }
    println!("settings: {}", extra.join(" "));
    let only = std::env::var("JLLM_BENCH_ONLY").unwrap_or_else(|_| "memory,ttft,speed".to_string());
    if only.contains("memory") {
        memory(&dir, &extra, dt)?;
    }
    if only.contains("ttft") {
        ttft(&dir, &extra)?;
    }
    if only.contains("speed") {
        speed(&dir, &extra)?;
    }
    Ok(())
}
