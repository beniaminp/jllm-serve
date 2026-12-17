//! Port of `ArchRefCheck.java`: the engine against the transformers reference of `scripts/hf-arch-ref.py` on a tiny
//! random model of one of the long-context families.
//!
//! `ArchRefCheck <model-dir> <metal-lib | -> [quant]`. The CPU backend path runs for models `CpuModel` supports; the
//! long-context/hybrid families wait for WP C6b / C7, and the Metal backend for WP X3.
#![forbid(unsafe_code)]

use jllm_base::{json, Value};
use jllm_cpu::cpu_backend::{CpuModel, CpuOptions};
use jllm_formats::QType;
use jllm_kv::KvDtype;
use jllm_model::backend::{Backend, Model};
use jllm_model::model_converter::ModelConverter;
use jllm_model::model_weights::ModelWeights;
use jllm_model::shard_provider::LocalShards;
use jllm_model::Architecture;
use std::path::Path;
use std::sync::Arc;

const TOL_CPU: f32 = 5e-5;

fn ints(v: &Value) -> Vec<i32> {
    v.as_array().unwrap().iter().map(|x| x.as_i64().unwrap_or(0) as i32).collect()
}

fn floats(p: &Path, n: usize) -> Result<Vec<f32>, String> {
    let b = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
    if b.len() != 4 * n {
        return Err(format!("{} has {} floats, expected {n}", p.display(), b.len() / 4));
    }
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn argmax(v: &[f32], off: usize, n: usize) -> usize {
    let mut best = 0;
    for i in 1..n {
        if v[off + i] > v[off + best] {
            best = i;
        }
    }
    best
}

fn last_logits(b: &mut Backend, prompt: &[i32], mut chunk: usize, vocab: usize) -> Result<Vec<f32>, String> {
    let mut logits = vec![0f32; vocab];
    chunk = chunk.min(b.max_batch());
    let mut pos = 0;
    while pos < prompt.len() {
        let n = chunk.min(prompt.len() - pos);
        let toks: Vec<u32> = prompt[pos..pos + n].iter().map(|&x| x as u32).collect();
        b.forward(&toks, pos, Some(&mut logits)).map_err(|e| e.to_string())?;
        pos += n;
    }
    Ok(logits)
}

fn check(label: &str, b: &mut Backend, prompt: &[i32], ids: &[i32], want: &[f32], vocab: usize, tol: f32) -> Result<usize, String> {
    let mut failures = 0usize;
    let n = ids.len();
    let mut got = vec![0f32; n * vocab];
    let batch = b.max_batch();
    let mut off = 0;
    while off < n {
        let m = batch.min(n - off);
        let mut part = vec![0f32; m * vocab];
        let toks: Vec<u32> = ids[off..off + m].iter().map(|&x| x as u32).collect();
        b.forward_all(&toks, off, &mut part, vocab).map_err(|e| e.to_string())?;
        got[off * vocab..(off + m) * vocab].copy_from_slice(&part);
        off += m;
    }
    let mut scale = 0f32;
    let mut err = 0f32;
    let mut argmax_wrong = 0usize;
    for i in 0..n {
        if argmax(&got, i * vocab, vocab) != argmax(want, i * vocab, vocab) {
            argmax_wrong += 1;
        }
    }
    for i in 0..got.len() {
        scale = scale.max(want[i].abs());
        err = err.max((got[i] - want[i]).abs());
    }
    if std::env::var("JLLM_ARCHREF_VERBOSE").is_ok_and(|v| v.eq_ignore_ascii_case("true")) {
        for i in 0..n {
            let mut e = 0f32;
            for j in 0..vocab {
                e = e.max((got[i * vocab + j] - want[i * vocab + j]).abs());
            }
            println!("    pos {i} err {e:.3e}");
        }
    }
    let ok = err / scale <= tol && argmax_wrong == 0;
    println!(
        "  {:<16} {} positions: max |logit - reference| {:.3e} ({:.2e} of max |logit| {:.3e}), argmax wrong at {}  {}",
        label,
        n,
        err,
        err / scale,
        scale,
        argmax_wrong,
        if ok { "ok" } else { "FAIL" }
    );
    if !ok {
        failures += 1;
    }
    // free-running greedy decoding from the prompt
    let mut seq = vec![0i32; ids.len()];
    seq[..prompt.len()].copy_from_slice(prompt);
    let mut logits = vec![0f32; vocab];
    let mut pos = 0;
    while pos < prompt.len() {
        let n = b.max_batch().min(prompt.len() - pos);
        let toks: Vec<u32> = prompt[pos..pos + n].iter().map(|&x| x as u32).collect();
        b.forward(&toks, pos, Some(&mut logits)).map_err(|e| e.to_string())?;
        pos += n;
    }
    let mut same = true;
    for s in prompt.len()..ids.len() {
        let next = argmax(&logits, 0, vocab) as i32;
        seq[s] = next;
        same &= next == ids[s];
        b.forward(&[next as u32], s, Some(&mut logits)).map_err(|e| e.to_string())?;
    }
    println!(
        "  {:<16} greedy {} ids from the prompt equal the reference's: {}",
        label,
        ids.len() - prompt.len(),
        if same { "ok".to_string() } else { format!("FAIL {:?}", &seq[prompt.len()..]) }
    );
    if !same {
        failures += 1;
    }
    // chunking invariance
    let whole = last_logits(b, prompt, prompt.len(), vocab)?;
    for chunk in [7usize, 1] {
        let cut = last_logits(b, prompt, chunk, vocab)?;
        let mut d = 0f32;
        for i in 0..vocab {
            d = d.max((cut[i] - whole[i]).abs());
        }
        let eq = d / scale <= if chunk == 1 { 2.0 * tol } else { tol };
        println!(
            "  {:<16} prompt in chunks of {} vs in one: max diff {:.3e}  {}",
            label,
            chunk,
            d,
            if eq { "ok" } else { "FAIL" }
        );
        if !eq {
            failures += 1;
        }
    }
    Ok(failures)
}

pub fn main(args: &[String]) -> Result<(), (i32, String)> {
    if args.is_empty() {
        return Err((1, "usage: ArchRefCheck <model-dir> <metal-lib | -> [quant]".to_string()));
    }
    let dir = Path::new(&args[0]);
    let lib = args.get(1).map(String::as_str).filter(|s| *s != "-");
    let quant = QType::parse(args.get(2).map(String::as_str).unwrap_or("q8")).map_err(|e| (1, e.to_string()))?;
    let ref_dir = dir.join("ref");
    let text = std::fs::read_to_string(ref_dir.join("ref.json"))
        .map_err(|e| (1, format!("{}: {e}", ref_dir.join("ref.json").display())))?;
    let refj = json::parse(&text).map_err(|e| (1, e.to_string()))?;
    let prompt = ints(refj.get("prompt").unwrap_or(&Value::Array(vec![])));
    let ids = ints(refj.get("ids").unwrap_or(&Value::Array(vec![])));
    let vocab = refj.num("vocab", 0) as usize;
    let want = floats(&ref_dir.join("logits.f32"), ids.len() * vocab).map_err(|e| (1, e))?;
    let arch = Architecture::load(dir).map_err(|e| (1, e.to_string()))?;
    println!("{}: {arch}", dir.file_name().map(|s| s.to_string_lossy()).unwrap_or_default());
    let mut failures = 0usize;
    let shards = LocalShards::new(dir);
    let w = ModelWeights::load(dir, &arch, quant, &shards, &ModelConverter).map_err(|e| (1, e.to_string()))?;
    let ctx = 64;
    let opts = CpuOptions { ctx, max_batch: 16, threads: 4, kv_dtype: KvDtype::F32, int8: false, deterministic: false };
    match CpuModel::new(Arc::new(w), opts) {
        Ok(cpu) => {
            let mut b = Backend::new(Arc::new(cpu) as Arc<dyn Model>).map_err(|e| (1, e.to_string()))?;
            failures += check("cpu", &mut b, &prompt, &ids, &want, vocab, TOL_CPU).map_err(|e| (1, e))?;
        }
        Err(e) => {
            let msg = e.to_string();
            if msg.contains("Unsupported") || msg.contains("WP ") {
                return Err((1, format!("Unsupported: {msg}")));
            }
            println!("  {:<16} FAIL: {msg}", "cpu");
            failures += 1;
        }
    }
    if lib.is_some() {
        return Err((1, "Unsupported: ArchRefCheck Metal backend (MetalBackend / HybridMetalBackend) — WP X3".to_string()));
    }
    println!("{}", if failures == 0 { "arch ref check passed".to_string() } else { format!("arch ref check FAILED: {failures}") });
    if failures > 0 {
        return Err((1, String::new()));
    }
    Ok(())
}
