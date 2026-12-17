//! Port of `RealWeightsCheck.java`: the engine (CPU backend) against the Hugging Face transformers reference written
//! by `scripts/real_ref.py` on a real published checkpoint.
//!
//! `RealWeightsCheck <model-dir> <ref-dir> [quant]` (`quant`: q8 by default). `-Dreal.prompts` / `-Dreal.lowDisk`
//! are read from `JLLM_REAL_PROMPTS` and `JLLM_REAL_LOW_DISK` here.
#![allow(clippy::collapsible_if, clippy::needless_range_loop, clippy::format_in_format_args)]
#![forbid(unsafe_code)]

use jllm_base::{json, Value};
use jllm_cpu::cpu_backend::{CpuModel, CpuOptions};
use jllm_formats::QType;
use jllm_kv::KvDtype;
use jllm_model::backend::{Backend, Model};
use jllm_model::model_converter::ModelConverter;
use jllm_model::model_weights::ModelWeights;
use jllm_model::shard_provider::{check_name, LocalShards, ShardProvider};
use jllm_model::Architecture;
use jllm_tokenizer::chat_template::ChatTemplate;
use jllm_tokenizer::{Message, Tokenizer};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

struct LowDisk {
    dir: PathBuf,
    local: LocalShards,
}

impl LowDisk {
    fn new(dir: &Path) -> LowDisk {
        LowDisk { dir: dir.to_path_buf(), local: LocalShards::new(dir) }
    }
}

impl ShardProvider for LowDisk {
    fn ensure(&self, file_name: &str) -> jllm_base::Result<PathBuf> {
        self.local.ensure(file_name)
    }

    fn release(&self, file_name: &str) -> jllm_base::Result<()> {
        let name = check_name(&self.dir, file_name)?;
        match std::fs::remove_file(self.dir.join(name)) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e.into()),
        }
    }
}

fn ints(v: &Value) -> Result<Vec<i32>, String> {
    let a = v.as_array().ok_or_else(|| "not a list".to_string())?;
    Ok(a.iter().map(|x| x.as_i64().unwrap_or(0) as i32).collect())
}

fn read_f32(p: &Path, count: usize) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
    if bytes.len() != count * 4 {
        return Err(format!("{}: {} bytes, expected {}", p.display(), bytes.len(), count * 4));
    }
    Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn prefill(b: &mut Backend, ids: &[i32], logits: &mut [f32]) -> Result<(), String> {
    let max = b.max_batch();
    let toks: Vec<u32> = ids.iter().map(|&x| x as u32).collect();
    let mut off = 0;
    while off < toks.len() {
        let c = max.min(toks.len() - off);
        b.forward(&toks[off..off + c], off, Some(logits)).map_err(|e| e.to_string())?;
        off += c;
    }
    Ok(())
}

/// Logits of positions `from .. all.length - 1`, one `vocab` row each (positions before `from` run with `forward`).
fn forward_all(b: &mut Backend, all: &[i32], vocab: usize, from: usize) -> Result<Vec<f32>, String> {
    let max = b.max_batch();
    let toks: Vec<u32> = all.iter().map(|&x| x as u32).collect();
    let mut out = vec![0f32; (all.len() - from) * vocab];
    let mut last = vec![0f32; vocab];
    let mut off = 0;
    while off < from {
        let c = max.min(from - off);
        b.forward(&toks[off..off + c], off, Some(&mut last)).map_err(|e| e.to_string())?;
        off += c;
    }
    off = from;
    while off < all.len() {
        let c = max.min(all.len() - off);
        let mut chunk = vec![0f32; c * vocab];
        b.forward_all(&toks[off..off + c], off, &mut chunk, vocab).map_err(|e| e.to_string())?;
        out[(off - from) * vocab..(off - from + c) * vocab].copy_from_slice(&chunk);
        off += c;
    }
    Ok(out)
}

fn argmax(a: &[f32], n: usize) -> usize {
    let mut best = 0;
    for i in 1..n {
        if a[i] > a[best] {
            best = i;
        }
    }
    best
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).fold(0.0f64, |m, (&x, &y)| m.max((x - y).abs() as f64))
}

fn max_abs(a: &[f32]) -> f64 {
    a.iter().fold(0.0f64, |m, &x| m.max((x as f64).abs()))
}

fn topk(a: &[f32], k: usize) -> Vec<usize> {
    let mut r = vec![0usize; k];
    let mut size = 0usize;
    for i in 0..a.len() {
        if size == k && a[i] <= a[r[k - 1]] {
            continue;
        }
        let mut j = if size < k {
            size += 1;
            size - 1
        } else {
            k - 1
        };
        while j > 0 && a[r[j - 1]] < a[i] {
            r[j] = r[j - 1];
            j -= 1;
        }
        r[j] = i;
    }
    r
}

fn overlap(a: &[usize], b: &[usize]) -> usize {
    let s: HashSet<usize> = a.iter().copied().collect();
    b.iter().filter(|x| s.contains(x)).count()
}

fn pearson(a: &[f32], b: &[f32]) -> f64 {
    let mut ma = 0f64;
    let mut mb = 0f64;
    for i in 0..a.len() {
        ma += a[i] as f64;
        mb += b[i] as f64;
    }
    ma /= a.len() as f64;
    mb /= b.len() as f64;
    let mut sab = 0f64;
    let mut saa = 0f64;
    let mut sbb = 0f64;
    for i in 0..a.len() {
        let x = a[i] as f64 - ma;
        let y = b[i] as f64 - mb;
        sab += x * y;
        saa += x * x;
        sbb += y * y;
    }
    sab / (saa * sbb).sqrt()
}

fn round4(x: f64) -> f64 {
    java_round(x * 1e4) / 1e4
}

fn java_round(x: f64) -> f64 {
    (x + 0.5).floor()
}

fn yn(b: Option<bool>) -> String {
    match b {
        None => "-".to_string(),
        Some(true) => "yes".to_string(),
        Some(false) => "NO".to_string(),
    }
}

fn f0(x: f64) -> String {
    format!("{}", (x + 0.5).floor() as i64)
}

fn json_num(x: f64) -> Value {
    if x.is_finite() { Value::Double(x) } else { Value::Null }
}

fn bool_val(b: bool) -> Value {
    Value::Bool(b)
}

fn concat(a: &[i32], b: &[i32]) -> Vec<i32> {
    let mut r = Vec::with_capacity(a.len() + b.len());
    r.extend_from_slice(a);
    r.extend_from_slice(b);
    r
}

pub fn main(args: &[String]) -> Result<(), (i32, String)> {
    if args.len() < 2 {
        return Err((1, "usage: RealWeightsCheck <model-dir> <ref-dir> [quant]".to_string()));
    }
    let dir = Path::new(&args[0]);
    let ref_dir = Path::new(&args[1]);
    let quant = QType::parse(args.get(2).map(String::as_str).unwrap_or("q8")).map_err(|e| (1, e.to_string()))?;
    let sel = std::env::var("JLLM_REAL_PROMPTS").ok().filter(|s| !s.trim().is_empty());
    let only: Option<Vec<String>> = sel.map(|s| s.split(',').map(|x| x.to_string()).collect());
    let ref_text = std::fs::read_to_string(ref_dir.join("ref.json"))
        .map_err(|e| (1, format!("{}: {e}", ref_dir.join("ref.json").display())))?;
    let refj = json::parse(&ref_text).map_err(|e| (1, e.to_string()))?;
    let arch = Architecture::load(dir).map_err(|e| (1, e.to_string()))?;
    let tok = Tokenizer::load(&dir.join("tokenizer.json")).map_err(|e| (1, e.to_string()))?;
    let fmt = match ChatTemplate::for_model_type_with(&arch.core().model_type, Some(&tok)) {
        Ok(f) => Some(f),
        Err(e) => {
            println!("no engine chat template: {e}");
            None
        }
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let vocab = arch.core().vocab_size;
    let mut results: Vec<Value> = Vec::new();
    let mut probe_ok = 0usize;
    let probes = refj.list("probes").cloned().unwrap_or_default();
    for o in &probes {
        let text = o.str("text", "");
        let want = ints(o.get("ids").unwrap_or(&Value::Array(vec![]))).map_err(|e| (1, e))?;
        let got = tok.encode(text);
        if want == got {
            probe_ok += 1;
        } else {
            println!("probe MISMATCH {}\n  ref {:?}\n  eng {:?}", json::write(&Value::Str(text.to_string())), want, got);
        }
    }
    let shards: Box<dyn ShardProvider> = if std::env::var("JLLM_REAL_LOW_DISK").is_ok_and(|v| v.eq_ignore_ascii_case("true")) {
        Box::new(LowDisk::new(dir))
    } else {
        Box::new(LocalShards::new(dir))
    };
    let w = ModelWeights::load(dir, &arch, quant, shards.as_ref(), &ModelConverter).map_err(|e| (1, e.to_string()))?;
    let opts = CpuOptions { ctx: 1024, max_batch: 64, threads, kv_dtype: KvDtype::F32, int8: false, deterministic: false };
    let cpu = CpuModel::new(Arc::new(w), opts).map_err(|e| (1, format!("{e}")))?;
    let mut b = Backend::new(Arc::new(cpu) as Arc<dyn Model>).map_err(|e| (1, e.to_string()))?;
    println!(
        "{} {} {} {} {} {} {} {} {} {} {} {}",
        fmt_col("prompt", 12, false),
        fmt_col("ids", 5, true),
        fmt_col("tmpl", 5, true),
        fmt_col("greedy", 5, true),
        fmt_col("1st-div", 8, true),
        fmt_col("ref-margin", 10, true),
        fmt_col("forced", 9, true),
        fmt_col("top20", 8, true),
        fmt_col("pearson", 8, true),
        fmt_col("q8-pearson", 9, true),
        fmt_col("q8-err", 7, true),
        fmt_col("time", 6, true)
    );
    let prompts = refj.list("prompts").cloned().unwrap_or_default();
    for o in &prompts {
        let t0 = Instant::now();
        let name = o.str("name", "?");
        if let Some(only) = &only {
            if !only.iter().any(|x| x == name) {
                continue;
            }
        }
        let kind = o.str("kind", "?");
        if let Some(err) = o.get("error").and_then(Value::as_str) {
            println!("{:<12} reference template refused it: {}", name, err);
            results.push(Value::obj([
                ("name", Value::Str(name.to_string())),
                ("skipped", Value::Str(err.to_string())),
            ]));
            continue;
        }
        let ids = ints(o.get("ids").unwrap_or(&Value::Array(vec![]))).map_err(|e| (1, e))?;
        let gen_ids = ints(o.get("gen").unwrap_or(&Value::Array(vec![]))).map_err(|e| (1, e))?;
        let steps = gen_ids.len();
        let ref_vocab = o.num("vocab", vocab as i64) as usize;
        let ref_logits = read_f32(&ref_dir.join(format!("{name}.f32")), steps * ref_vocab).map_err(|e| (1, e))?;
        let n = vocab.min(ref_vocab);
        let ids_match: Option<bool>;
        let mut tmpl_match: Option<bool> = None;
        if kind == "chat" {
            if let Some(fmt) = &fmt {
                let mut msgs = Vec::new();
                for m in o.list("messages").cloned().unwrap_or_default() {
                    msgs.push(Message::new(m.str("role", ""), m.str("content", "")));
                }
                let text = fmt.render(&msgs, true, true).map_err(|e| (1, e.to_string()))?;
                tmpl_match = Some(text == o.str("text", ""));
                if tmpl_match == Some(false) {
                    println!(
                        "{name} template MISMATCH\n  ref {}\n  eng {}",
                        json::write(&Value::Str(o.str("text", "").to_string())),
                        json::write(&Value::Str(text))
                    );
                }
                let eng = fmt.render_tokens(&tok, &msgs, true, true).map_err(|e| (1, e.to_string()))?;
                ids_match = Some(eng == ids);
                if ids_match == Some(false) {
                    println!("{name} ids MISMATCH\n  ref {ids:?}\n  eng {eng:?}");
                }
            } else {
                ids_match = None;
            }
        } else {
            let enc = tok.encode(o.str("text", ""));
            let bos = tok.prompt_bos();
            let eng = if bos >= 0 { concat(&[bos], &enc) } else { enc };
            ids_match = Some(eng == ids);
            if ids_match == Some(false) {
                println!("{name} ids MISMATCH\n  ref {ids:?}\n  eng {eng:?}");
            }
        }
        // free-running greedy from the reference's prompt ids
        let mut logits = vec![0f32; vocab];
        prefill(&mut b, &ids, &mut logits).map_err(|e| (1, e))?;
        let mut mine = vec![0i32; steps];
        let mut pos = ids.len();
        for s in 0..steps {
            mine[s] = argmax(&logits, n) as i32;
            if s + 1 < steps {
                b.forward(&[mine[s] as u32], pos, Some(&mut logits)).map_err(|e| (1, e.to_string()))?;
                pos += 1;
            }
        }
        let mut div = 0usize;
        while div < steps && mine[div] == gen_ids[div] {
            div += 1;
        }
        let mut ref_margin = f64::NAN;
        if div < steps {
            let o0 = div * ref_vocab;
            ref_margin = (ref_logits[o0 + gen_ids[div] as usize] - ref_logits[o0 + mine[div] as usize]) as f64;
        }
        // teacher-forced over the reference's ids
        let all = concat(&ids, &gen_ids[..steps.saturating_sub(1)]);
        let rows = forward_all(&mut b, &all, vocab, ids.len().saturating_sub(1)).map_err(|e| (1, e))?;
        let mut forced = 0usize;
        let mut overlap_sum = 0f64;
        let mut pearson_sum = 0f64;
        let mut min_pearson = 1f64;
        let q8_path = ref_dir.join(format!("{name}.q8.f32"));
        let q8_logits = if quant == QType::Q8_0 && q8_path.is_file() {
            Some(read_f32(&q8_path, steps * ref_vocab).map_err(|e| (1, e))?)
        } else {
            None
        };
        let mut q8_pearson = 0f64;
        let mut q8_err = 0f64;
        let mut q8_argmax = 0usize;
        for s in 0..steps {
            let e = &rows[s * vocab..s * vocab + n];
            let r = &ref_logits[s * ref_vocab..s * ref_vocab + n];
            if argmax(e, n) == gen_ids[s] as usize {
                forced += 1;
            }
            overlap_sum += overlap(&topk(e, 20), &topk(r, 20)) as f64 / 20.0;
            let p = pearson(e, r);
            pearson_sum += p;
            min_pearson = min_pearson.min(p);
            if let Some(ql) = &q8_logits {
                let q = &ql[s * ref_vocab..s * ref_vocab + n];
                q8_pearson += pearson(e, q);
                q8_err = q8_err.max(max_abs_diff(e, q) / max_abs(q));
                q8_argmax += (argmax(e, n) == argmax(q, n)) as usize;
            }
        }
        let q8_pearson_mean = if q8_logits.is_some() { q8_pearson / steps as f64 } else { 0.0 };
        let overlap_mean = overlap_sum / steps as f64;
        let pearson_mean = pearson_sum / steps as f64;
        let time_s = t0.elapsed().as_secs_f64();
        let q8p = if q8_logits.is_some() { format!("{:.6}", q8_pearson_mean) } else { "-".to_string() };
        let q8e = if q8_logits.is_some() { format!("{:.2}%", 100.0 * q8_err) } else { "-".to_string() };
        let first_col = if div < steps { div.to_string() } else { "-".to_string() };
        let margin_col = if div < steps { format!("{:.3}", ref_margin) } else { "-".to_string() };
        println!(
            "{} {} {} {} {} {} {} {} {} {} {} {}s",
            fmt_col(name, 12, false),
            fmt_col(&yn(ids_match), 5, true),
            fmt_col(&yn(tmpl_match), 5, true),
            format!("{:>3}/{steps}", div),
            fmt_col(&first_col, 8, true),
            fmt_col(&margin_col, 10, true),
            format!("{:>6}/{steps}", forced),
            format!("{overlap_mean:>8.3}"),
            format!("{pearson_mean:>8.5}"),
            fmt_col(&q8p, 9, true),
            fmt_col(&q8e, 7, true),
            fmt_col(&f0(time_s), 5, true),
        );
        if div < steps {
            println!("  ref {gen_ids:?}\n  eng {mine:?}");
        }
        let mut pairs: Vec<(String, Value)> = Vec::new();
        pairs.push(("name".into(), Value::Str(name.to_string())));
        pairs.push(("kind".into(), Value::Str(kind.to_string())));
        pairs.push(("ids_match".into(), match ids_match { Some(b) => bool_val(b), None => Value::Null }));
        pairs.push(("template_match".into(), match tmpl_match { Some(b) => bool_val(b), None => Value::Null }));
        pairs.push(("greedy_prefix".into(), Value::Long(div as i64)));
        pairs.push(("steps".into(), Value::Long(steps as i64)));
        pairs.push(("first_divergence".into(), if div < steps { Value::Long(div as i64) } else { Value::Null }));
        pairs.push(("ref_margin".into(), if div < steps { json_num(round4(ref_margin)) } else { Value::Null }));
        pairs.push(("forced_match".into(), Value::Long(forced as i64)));
        pairs.push(("top20_overlap".into(), json_num(round4(overlap_mean))));
        pairs.push(("pearson_mean".into(), json_num(java_round(pearson_mean * 1e7) / 1e7)));
        pairs.push(("pearson_min".into(), json_num(java_round(min_pearson * 1e7) / 1e7)));
        if q8_logits.is_some() {
            pairs.push(("q8ref_pearson_mean".into(), json_num(java_round(q8_pearson_mean * 1e7) / 1e7)));
            pairs.push(("q8ref_max_rel_err".into(), json_num(round4(q8_err))));
            pairs.push(("q8ref_argmax_match".into(), Value::Long(q8_argmax as i64)));
        }
        pairs.push(("engine_gen".into(), Value::Array(mine.iter().map(|&x| Value::Long(x as i64)).collect())));
        results.push(Value::Object(pairs.into_iter().collect()));
    }
    println!("tokenizer probes: {probe_ok}/{}", probes.len());
    let out = Value::Object(
        [
            ("model_type".to_string(), Value::Str(arch.core().model_type.clone())),
            ("quant".to_string(), Value::Str(quant.name().to_string())),
            ("reference_dtype".to_string(), Value::Str(refj.str("dtype", "?").to_string())),
            ("transformers".to_string(), Value::Str(refj.str("transformers", "?").to_string())),
            ("probes_match".to_string(), Value::Long(probe_ok as i64)),
            ("probes".to_string(), Value::Long(probes.len() as i64)),
            ("prompts".to_string(), Value::Array(results)),
        ]
        .into_iter()
        .collect(),
    );
    let suffix = match &only {
        None => String::new(),
        Some(v) => format!("-{}", v.join("+")),
    };
    let out_path = ref_dir.join(format!("result-{}{suffix}.json", quant.name().to_lowercase()));
    std::fs::write(&out_path, json::write(&out)).map_err(|e| (1, format!("{}: {e}", out_path.display())))?;
    Ok(())
}

fn fmt_col(s: &str, width: usize, right: bool) -> String {
    if right {
        format!("{s:>width$}")
    } else {
        format!("{s:<width$}")
    }
}
