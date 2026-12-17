//! Port of `GgufFamiliesCheck.java`: GGUF files of every model family jllm runs from safetensors, written with
//! [`crate::hf_to_gguf`] from the tiny random checkpoints of `scripts/make-tiny-model.py`, loaded, and compared.
//!
//! `gguf-families-check [--llama-cpp] [--keep DIR] [name...] [--hf DIR...]`. Models whose CPU backend is a later
//! work package (Mamba, hybrids, MoE, MLA: WP C6b/C7) report `Unsupported(... WP ...)` and count as failed checks.
#![allow(clippy::explicit_counter_loop, clippy::collapsible_if, clippy::needless_range_loop)]
#![forbid(unsafe_code)]

use crate::hf_to_gguf::{self, Outtype};
use jllm_cpu::cpu_backend::{CpuModel, CpuOptions};
use jllm_formats::QType;
use jllm_kv::KvDtype;
use jllm_model::attention::Attention;
use jllm_model::backend::{Backend, Model as ModelTrait};
use jllm_model::gguf::GgufModel;
use jllm_model::model_converter::ModelConverter;
use jllm_model::model_weights::ModelWeights;
use jllm_model::shard_provider::LocalShards;
use jllm_model::Architecture;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

struct Model {
    name: &'static str,
    tol: f64,
    llama_tol: f64,
    args: &'static [&'static str],
}

const GPT_OSS_YARN: &str = "rope_scaling={\"rope_type\":\"yarn\",\"factor\":32.0,\"beta_fast\":32.0,\"beta_slow\":1.0,\"truncate\":true,\"original_max_position_embeddings\":16}";
const YARN_EQ: &str = "rope_scaling={\"type\":\"yarn\",\"factor\":4.0,\"original_max_position_embeddings\":64,\"beta_fast\":32,\"beta_slow\":1,\"mscale\":0.707,\"mscale_all_dim\":0.707}";

fn models() -> Vec<Model> {
    vec![
        Model { name: "llama", tol: 2e-5, llama_tol: 2e-3, args: &["llama"] },
        Model { name: "llama-bias", tol: 2e-5, llama_tol: 2e-3, args: &["llama", "--attention-bias"] },
        Model { name: "mistral3", tol: 2e-5, llama_tol: 2e-3, args: &["llama", "--gguf-arch", "mistral3"] },
        Model { name: "llama-fused-qkv", tol: 2e-5, llama_tol: 2e-3, args: &["llama", "--fuse-qkv"] },
        Model { name: "qwen2-fused-qkv", tol: 2e-5, llama_tol: 2e-3, args: &["qwen2", "--set", "use_sliding_window=false", "--fuse-qkv"] },
        Model { name: "llama3rope", tol: 2e-5, llama_tol: 2e-3, args: &["llama3rope"] },
        Model { name: "mistral", tol: 2e-5, llama_tol: 2e-3, args: &["mistral", "--set", "sliding_window=null"] },
        Model { name: "qwen2", tol: 2e-5, llama_tol: 2e-3, args: &["qwen2", "--set", "use_sliding_window=false"] },
        Model { name: "qwen3moe", tol: 2e-5, llama_tol: 2e-3, args: &["qwen3moeall"] },
        Model { name: "gemma2", tol: 2e-5, llama_tol: 2e-3, args: &["gemma2", "--set", "query_pre_attn_scalar=64"] },
        Model { name: "gemma3", tol: 2e-5, llama_tol: 2e-3, args: &["gemma3", "--set", "query_pre_attn_scalar=32"] },
        Model { name: "gemma3mm", tol: 2e-5, llama_tol: 2e-3, args: &["gemma3mm", "--set", "query_pre_attn_scalar=32"] },
        Model { name: "phi3-long", tol: 2e-5, llama_tol: 2e-3, args: &["phi3nowin"] },
        Model { name: "phi3-short", tol: 2e-5, llama_tol: 2e-3, args: &["phi3short", "--set", "original_max_position_embeddings=256"] },
        Model { name: "phi3-plain", tol: 2e-5, llama_tol: 2e-3, args: &["phi3mha", "--set", "sliding_window=null"] },
        Model { name: "glm", tol: 2e-5, llama_tol: 2e-3, args: &["glm", "--set", "rms_norm_eps=1e-5"] },
        Model { name: "glm4", tol: 2e-5, llama_tol: 2e-3, args: &["glm4"] },
        Model { name: "mamba", tol: 2e-5, llama_tol: 2e-3, args: &["mamba"] },
        Model { name: "mamba3", tol: 2e-5, llama_tol: 2e-3, args: &["mamba3"] },
        Model { name: "deepseek-v2", tol: 2e-5, llama_tol: 2e-3, args: &["deepseek_v2", "--set", "num_hidden_layers=27", "--set", "n_group=1", "--set", "topk_group=1", "--set", "topk_method=\"greedy\""] },
        Model { name: "deepseek-v2q", tol: 2e-5, llama_tol: 2e-3, args: &["deepseek_v2q", "--set", "n_group=1", "--set", "topk_group=1", "--set", "topk_method=\"greedy\"", "--set", "routed_scaling_factor=1.0", "--set", YARN_EQ] },
        Model { name: "deepseek-v2-scaled", tol: 2e-5, llama_tol: 2e-3, args: &["deepseek_v2q", "--set", "n_group=1", "--set", "topk_group=1", "--set", "topk_method=\"greedy\"", "--set", "norm_topk_prob=false", "--set", "routed_scaling_factor=2.5", "--set", YARN_EQ] },
        Model { name: "deepseek-v3", tol: 2e-5, llama_tol: 2e-3, args: &["deepseek_v3"] },
        Model { name: "deepseek-v3-fused-exps", tol: 2e-5, llama_tol: 2e-3, args: &["deepseek_v3", "--fuse-gate-up-exps"] },
        Model { name: "gpt-oss", tol: 2e-5, llama_tol: 2e-3, args: &["gptoss", "--set", "swiglu_limit=7.0", "--set", GPT_OSS_YARN] },
        Model { name: "gpt-oss-mxfp4", tol: 2e-5, llama_tol: 2e-3, args: &["gptoss_mxfp4", "--set", "swiglu_limit=7.0", "--set", GPT_OSS_YARN] },
        Model { name: "llama4", tol: 2e-5, llama_tol: 2e-3, args: &["llama4", "--set", "attention_chunk_size=8192", "--set", "floor_scale=8192", "--set", "attn_scale=0.1"] },
        Model { name: "llama4-mix", tol: 2e-5, llama_tol: 2e-3, args: &["llama4mix", "--set", "attention_chunk_size=8192", "--set", "floor_scale=8192", "--set", "attn_scale=0.1"] },
        Model { name: "granite4", tol: 2e-5, llama_tol: 2e-3, args: &["granite", "--set", "mamba_n_groups=1"] },
        Model { name: "nemotron-h", tol: 2e-5, llama_tol: 2e-3, args: &["nemotronh", "--set", "time_step_min=0.0"] },
        Model { name: "jamba", tol: 2e-5, llama_tol: 2e-3, args: &["jamba"] },
    ]
}

const PROMPT: [i32; 12] = [1, 7, 42, 99, 13, 5, 250, 8, 77, 31, 600, 9];

struct Ctx {
    passed: usize,
    failed: usize,
    root: PathBuf,
}

impl Ctx {
    fn check(&mut self, ok: bool, what: &str) -> bool {
        if ok {
            self.passed += 1;
        } else {
            self.failed += 1;
            println!("FAIL: {what}");
        }
        ok
    }
}

fn max_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f64 {
    let mut worst = 0f64;
    let mut mag = 1e-9f64;
    for i in 0..a.len() {
        for j in 0..a[i].len() {
            worst = worst.max((a[i][j] - b[i][j]).abs() as f64);
            mag = mag.max(a[i][j].abs() as f64);
        }
    }
    worst / mag
}

fn argmax(a: &[f32]) -> usize {
    let mut b = 0;
    for i in 1..a.len() {
        if a[i] > a[b] {
            b = i;
        }
    }
    b
}

fn backend(w: Arc<ModelWeights>) -> Result<Backend, String> {
    let opts = CpuOptions { ctx: 64, max_batch: 16, threads: 4, kv_dtype: KvDtype::F32, int8: false, deterministic: false };
    let cpu = CpuModel::new(w, opts).map_err(|e| e.to_string())?;
    Backend::new(Arc::new(cpu) as Arc<dyn ModelTrait>).map_err(|e| e.to_string())
}

fn logits(w: Arc<ModelWeights>, prompt: &[i32]) -> Result<Vec<Vec<f32>>, String> {
    let vocab = w.arch.core().vocab_size;
    let mut b = backend(w)?;
    let mut out = vec![vec![0f32; vocab]; 4];
    let toks: Vec<u32> = prompt.iter().map(|&x| x as u32).collect();
    b.forward(&toks, 0, Some(&mut out[0])).map_err(|e| e.to_string())?;
    let mut pos = prompt.len();
    for i in 0..3 {
        let next = argmax(&out[i]) as u32;
        b.forward(&[next], pos, Some(&mut out[i + 1])).map_err(|e| e.to_string())?;
        pos += 1;
    }
    Ok(out)
}

fn python_model(out: &Path, m: &Model, repo: &Path) -> bool {
    let mut c = Command::new("python3");
    c.current_dir(repo).arg("scripts/make-tiny-model.py").arg(out);
    for a in m.args {
        c.arg(a);
    }
    match c.output() {
        Ok(o) if o.status.success() => true,
        Ok(o) => {
            println!("make-tiny-model.py failed for {}: {}{}", m.name, String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
            false
        }
        Err(e) => {
            println!("make-tiny-model.py failed for {}: {e}", m.name);
            false
        }
    }
}

fn has_arg(m: &Model, key: &str) -> bool {
    m.args.contains(&key)
}

fn arg_after<'a>(m: &'a Model, key: &str) -> Option<&'a str> {
    let i = m.args.iter().position(|a| *a == key)?;
    m.args.get(i + 1).copied()
}

fn run_one(ctx: &mut Ctx, m0: &Model, llama_debug: Option<&str>, repo: &Path) -> Result<(), String> {
    let hf = if m0.args.is_empty() { PathBuf::from(m0.name) } else { ctx.root.join(format!("hf-{}", m0.name)) };
    if !m0.args.is_empty() && !python_model(&hf, m0, repo) {
        ctx.check(false, &format!("{}: tiny model", m0.name));
        return Ok(());
    }
    let name = if m0.args.is_empty() { hf.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default() } else { m0.name.to_string() };
    let m = Model { name: Box::leak(name.into_boxed_str()), tol: m0.tol, llama_tol: m0.llama_tol, args: m0.args };
    let f32p = ctx.root.join(format!("{}-f32.gguf", m.name));
    let q8p = ctx.root.join(format!("{}-q8.gguf", m.name));
    let deq = ctx.root.join(format!("{}-deq.gguf", m.name));
    let arch_override = arg_after(&m, "--gguf-arch").map(|s| s.to_string());
    let hf_arch = jllm_model::arch::Architecture::load(&hf).map_err(|e| e.to_string())?;
    let mla = matches!(&hf_arch, Architecture::Decoder(d) if matches!(d.attention(), Attention::Mla(_)));
    let fq = has_arg(&m, "--fuse-qkv");
    let fg = has_arg(&m, "--fuse-gate-up-exps");
    let mk = |out: &Path, t: Outtype, legacy: bool, dq: bool| -> Result<String, String> {
        hf_to_gguf::convert(&hf, out, hf_to_gguf::Options { outtype: t, legacy_mla: legacy, fuse_qkv: fq, fuse_gate_up_exps: fg, arch_override: arch_override.clone(), dequant_raw: dq })
    };
    let arch_written = mk(&f32p, Outtype::F32, mla, false)?;
    let mut f32split = f32p.clone();
    if mla {
        f32split = ctx.root.join(format!("{}-f32split.gguf", m.name));
        mk(&f32split, Outtype::F32, false, false)?;
    }
    mk(&q8p, Outtype::Q8_0, false, false)?;
    mk(&deq, Outtype::DeqQ8_0, false, false)?;
    let mut deq_f32 = deq.clone();
    if m.name.ends_with("-mxfp4") {
        deq_f32 = ctx.root.join(format!("{}-deqf32.gguf", m.name));
        mk(&deq_f32, Outtype::DeqQ8_0, false, true)?;
    }
    let vocab = hf_arch.core().vocab_size;
    let shards = LocalShards::new(&hf);
    let hfw = ModelWeights::load(&hf, &hf_arch, QType::Q8_0, &shards, &ModelConverter).map_err(|e| e.to_string())?;
    let reference = match logits(Arc::new(hfw), &PROMPT) {
        Ok(r) => r,
        Err(e) => {
            ctx.check(false, &format!("{}: safetensors logits: {e}", m.name));
            return Ok(());
        }
    };
    let g = GgufModel::open(&f32p).map_err(|e| e.to_string())?;
    let d = g.architecture().core().description.clone();
    println!("{:<12} {:<10} {}", m.name, arch_written, d);
    ctx.check(g.architecture().core().vocab_size == vocab, &format!("{}: vocab", m.name));
    match (|| -> Result<Vec<Vec<f32>>, String> {
        let w = g.weights().map_err(|e| e.to_string())?;
        logits(Arc::new(w), &PROMPT)
    })() {
        Ok(gg) => {
            let diff = max_diff(&reference, &gg);
            ctx.check(diff < m.tol, &format!("{}: GGUF F32 vs safetensors, max relative logit diff {} (bound {})", m.name, diff, m.tol));
            println!("{:<12}   F32 gguf vs safetensors: {:.2e}", "", diff);
        }
        Err(e) => {
            ctx.check(false, &format!("{}: GGUF F32 logits: {e}", m.name));
            return Ok(());
        }
    }
    let a = match (|| -> Result<Vec<Vec<f32>>, String> {
        let g = GgufModel::open(&q8p).map_err(|e| e.to_string())?;
        logits(Arc::new(g.weights().map_err(|e| e.to_string())?), &PROMPT)
    })() {
        Ok(v) => v,
        Err(e) => {
            ctx.check(false, &format!("{}: Q8_0 logits: {e}", m.name));
            return Ok(());
        }
    };
    let b = match (|| -> Result<Vec<Vec<f32>>, String> {
        let g = GgufModel::open(&deq).map_err(|e| e.to_string())?;
        logits(Arc::new(g.weights().map_err(|e| e.to_string())?), &PROMPT)
    })() {
        Ok(v) => v,
        Err(e) => {
            ctx.check(false, &format!("{}: dequantized logits: {e}", m.name));
            return Ok(());
        }
    };
    let diff = max_diff(&b, &a);
    ctx.check(diff < 2e-4, &format!("{}: Q8_0 in place vs the same values as F32: {}", m.name, diff));
    let vs = max_diff(&reference, &a);
    ctx.check(vs < if hf_arch.core().layers > 20 { 0.5 } else { 0.05 }, &format!("{}: Q8_0 GGUF vs safetensors within quantization noise: {}", m.name, vs));
    println!("{:<12}   Q8_0 in place vs F32 of the same values: {:.2e}; vs safetensors {:.2e}", "", diff, vs);
    if let Some(lib) = llama_debug {
        llama_cpp(ctx, lib, &m, &deq_f32, vocab, true)?;
        llama_cpp(ctx, lib, &m, &f32split, vocab, false)?;
    }
    Ok(())
}

fn llama_cpp(ctx: &mut Ctx, exe: &str, m: &Model, gguf: &Path, vocab: usize, strict: bool) -> Result<(), String> {
    let out = ctx.root.join(format!("llcpp-{}", gguf.file_name().unwrap().to_string_lossy()));
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let o = Command::new(exe)
        .args(["-m"])
        .arg(gguf)
        .args(["-p", "Hello my name is", "--save-logits", "--logits-output-dir"])
        .arg(&out)
        .args(["-ngl", "0", "-ctk", "f32", "-ctv", "f32", "-fa", "off", "-c", "64"])
        .output()
        .map_err(|e| format!("llama-debug: {e}"))?;
    if !o.status.success() {
        let log = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
        ctx.check(false, &format!("{}: llama.cpp could not run the file: {}", m.name, log.chars().rev().take(300).collect::<String>().chars().rev().collect::<String>()));
        return Ok(());
    }
    let mut bin: Option<PathBuf> = None;
    let mut tokens: Option<PathBuf> = None;
    for e in std::fs::read_dir(&out).map_err(|e| e.to_string())?.flatten() {
        let n = e.file_name().to_string_lossy().into_owned();
        if n.ends_with("-tokens.bin") {
            tokens = Some(e.path());
        } else if n.ends_with(".bin") {
            bin = Some(e.path());
        }
    }
    let tb = std::fs::read(tokens.ok_or("no tokens file")?).map_err(|e| e.to_string())?;
    let ids: Vec<i32> = tb.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let lb = std::fs::read(bin.ok_or("no logits file")?).map_err(|e| e.to_string())?;
    let theirs: Vec<f32> = lb.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    ctx.check(theirs.len() == vocab, &format!("{}: llama.cpp logits have {} entries, expected {vocab}", m.name, theirs.len()));
    let g = GgufModel::open(gguf).map_err(|e| e.to_string())?;
    let w = Arc::new(g.weights().map_err(|e| e.to_string())?);
    let mut b = backend(w)?;
    let mut ours = vec![0f32; vocab];
    let toks: Vec<u32> = ids.iter().map(|&x| x as u32).collect();
    b.forward(&toks, 0, Some(&mut ours)).map_err(|e| e.to_string())?;
    let mut worst = 0f64;
    let mut mag = 1e-9f64;
    for i in 0..vocab {
        worst = worst.max((ours[i] - theirs[i]).abs() as f64);
        mag = mag.max(theirs[i].abs() as f64);
    }
    let same = argmax(&ours) == argmax(&theirs);
    if strict {
        ctx.check(worst / mag < m.llama_tol, &format!("{}: jllm vs llama.cpp max logit diff {} (bound {})", m.name, worst / mag, m.llama_tol));
        ctx.check(same, &format!("{}: same top token as llama.cpp", m.name));
    }
    println!(
        "{:<12}   {} ({} prompt tokens): max logit diff {:.2e} of max |logit| {:.2}, top token {}",
        "",
        if strict { "llama.cpp vs jllm on Q8_0-rounded F32 weights" } else { "llama.cpp float weights vs jllm Q8_0 (the quantization floor)" },
        ids.len(),
        worst / mag,
        mag,
        if same { "same" } else { "DIFFERENT" }
    );
    Ok(())
}

fn find_llama_debug() -> Option<String> {
    let is_exec = |p: &Path| {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        }
        #[cfg(not(unix))]
        {
            std::fs::metadata(p).is_ok_and(|m| m.is_file())
        }
    };
    if let Ok(e) = std::env::var("LLAMA_DEBUG") {
        if is_exec(Path::new(&e)) {
            return Some(e);
        }
    }
    if let Ok(path) = std::env::var("PATH") {
        for d in path.split(':') {
            let p = Path::new(d).join("llama-debug");
            if is_exec(&p) {
                return Some(p.to_string_lossy().into_owned());
            }
        }
    }
    None
}

pub fn main(args: &[String]) -> Result<(), (i32, String)> {
    let mut llama = false;
    let mut keep: Option<PathBuf> = None;
    let mut only: Vec<String> = Vec::new();
    let mut hf_dirs: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--llama-cpp" => llama = true,
            "--keep" => {
                i += 1;
                keep = Some(PathBuf::from(args.get(i).ok_or((2, "--keep DIR".to_string()))?));
            }
            "--hf" => {
                i += 1;
                hf_dirs.push(args.get(i).ok_or((2, "--hf DIR".to_string()))?.clone());
            }
            other => only.push(other.to_string()),
        }
        i += 1;
    }
    let py = Command::new("python3").arg("--version").output();
    if !matches!(py, Ok(ref o) if o.status.success()) {
        println!("gguf families: skipped (python3 is needed for scripts/make-tiny-model.py)");
        return Ok(());
    }
    let llama_debug = if llama { find_llama_debug() } else { None };
    if llama && llama_debug.is_none() {
        println!("llama.cpp: llama-debug not found (set LLAMA_DEBUG), skipping the llama.cpp comparison");
    }
    let root = match &keep {
        Some(k) => {
            std::fs::create_dir_all(k).map_err(|e| (1, e.to_string()))?;
            k.clone()
        }
        None => {
            let d = std::env::temp_dir().join(format!("gguf-families-{}", std::process::id()));
            std::fs::create_dir_all(&d).map_err(|e| (1, e.to_string()))?;
            d
        }
    };
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut ctx = Ctx { passed: 0, failed: 0, root: root.clone() };
    for m in models() {
        if (!only.is_empty() || !hf_dirs.is_empty()) && !only.contains(&m.name.to_string()) {
            continue;
        }
        if let Err(e) = run_one(&mut ctx, &m, llama_debug.as_deref(), &repo) {
            ctx.check(false, &format!("{}: {e}", m.name));
        }
    }
    for d in hf_dirs {
        let leaked: &'static str = Box::leak(d.clone().into_boxed_str());
        let m = Model { name: leaked, tol: 5e-3, llama_tol: 5e-3, args: &[] };
        if let Err(e) = run_one(&mut ctx, &m, llama_debug.as_deref(), &repo) {
            ctx.check(false, &format!("{d}: {e}"));
        }
    }
    if keep.is_none() {
        let _ = std::fs::remove_dir_all(&root);
    }
    println!("gguf families: {} checks passed, {} failed", ctx.passed, ctx.failed);
    if ctx.failed > 0 {
        Err((1, String::new()))
    } else {
        Ok(())
    }
}
