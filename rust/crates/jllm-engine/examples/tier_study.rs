//! Port of `TierStudy.java`: measuring program for docs/26 §26.5: grows one conversation through the given context
//! lengths and prints prefill / decode speed and the memory report after each stage.
//!
//! `tier_study <model dir> <lengths, e.g. 2048,8192,16384> [settings: --key value ...]`
#![allow(clippy::collapsible_if)]
use jllm_base::{Settings, Value};
use jllm_engine::loader::ModelLoader;
use jllm_engine::sampling::SamplingParams;
use std::path::Path;
use std::time::Instant;

fn java_map(v: &Value) -> String {
    match v {
        Value::Object(m) => {
            let parts: Vec<String> = m.iter().map(|(k, val)| format!("{k}={}", java_map(val))).collect();
            format!("{{{}}}", parts.join(", "))
        }
        Value::Array(a) => {
            let parts: Vec<String> = a.iter().map(java_map).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::Str(s) => s.clone(),
        other => jllm_base::json::write(other),
    }
}

fn str_or_null(v: &Value, key: &str) -> String {
    match v.get(key) {
        Some(Value::Str(s)) => s.clone(),
        Some(Value::Null) | None => "null".to_string(),
        Some(other) => jllm_base::json::write(other),
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("tier_study: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        return Err("usage: tier_study <model dir> <lengths> [settings...]".to_string());
    }
    let dir = Path::new(&args[0]);
    let lengths: Vec<usize> = args[1]
        .split(',')
        .map(|s| s.parse::<usize>().map_err(|_| format!("length: {s}")))
        .collect::<Result<_, _>>()?;
    let parent = std::path::absolute(dir)
        .map_err(|e| e.to_string())?
        .parent()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut a: Vec<String> = vec!["--model.dir".into(), parent, "--engine.speculative".into(), "off".into()];
    a.extend(args[2..].iter().cloned());
    let st = Settings::load(&a).map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    let hub = ModelLoader::hub(&st).map_err(|e| e.to_string())?;
    let name = dir.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let l = ModelLoader::load_slots(&st, &hub, &name, 1).map_err(|e| e.to_string())?;
    let e = l.engine();
    println!("loaded {} in {:.1} s", e.model().name(), t0.elapsed().as_secs_f64());
    let target = lengths.last().copied().unwrap_or(0) * 9;
    let mut sb = String::new();
    let mut i = 0usize;
    while sb.len() < target {
        sb.push_str(&format!("item {i} of the list, "));
        i += 1;
    }
    let all = e.tokenizer().encode(&sb);
    println!("context | prefill tok/s (new tokens) | decode tok/s | experts on the CPU (GB) | KV hot cap / committed (blocks) | KV mode");
    let greedy = SamplingParams::new(0.0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, 1, 32, vec![]).map_err(|e| e.to_string())?;
    for &len in &lengths {
        let mut prompt: Vec<i32> = all.iter().take(len).copied().collect();
        if prompt.len() < len {
            prompt.resize(len, 0);
        }
        let r = e
            .generate_choices(&prompt, &greedy, &jllm_engine::engine::Decoding::none(), 1, None, &|| false)
            .map_err(|e| e.to_string())?
            .into_iter()
            .next()
            .expect("completion");
        let s = r.stats;
        let fresh = s.prompt_tokens.saturating_sub(s.cached_tokens);
        let rep = e.with_backend(|b| b.memory_report()).map_err(|e| e.to_string())?;
        let mut cpu_gb = 0.0f64;
        let mut hot = "-".to_string();
        let mut mode = "-".to_string();
        if let Some(rep) = &rep {
            if let Some(ex) = rep.get("experts") {
                if let Some(n) = ex.get("onCpuBytes").and_then(Value::as_f64) {
                    cpu_gb = n / 1e9;
                }
            }
            if let Some(kv) = rep.get("kv") {
                mode = str_or_null(kv, "mode");
                if let Some(h) = kv.get("hot") {
                    if !matches!(h, Value::Null) {
                        hot = format!(
                            "{} / {}",
                            h.get("capBlocks").map(java_map).unwrap_or_else(|| "null".into()),
                            h.get("committedBlocks").map(java_map).unwrap_or_else(|| "null".into())
                        );
                    }
                }
            }
        }
        let prefill = if s.prefill_ms > 0.0 { fresh as f64 / (s.prefill_ms / 1000.0) } else { 0.0 };
        let decode = if s.decode_ms > 0.0 { s.generated_tokens as f64 / (s.decode_ms / 1000.0) } else { 0.0 };
        println!("{len} | {prefill:.0} ({fresh}) | {decode:.1} | {cpu_gb:.2} | {hot} | {mode}");
    }
    let rep = e.with_backend(|b| b.memory_report()).map_err(|e| e.to_string())?;
    if let Some(rep) = &rep {
        if let Some(p @ Value::Object(_)) = rep.get("plan") {
            println!("plan: {}", java_map(p));
        }
    }
    Ok(())
}
