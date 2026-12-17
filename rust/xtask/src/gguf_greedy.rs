//! Port of `GgufGreedy.java`: greedy decoding of a Qwen3-Next / Qwen3.5 GGUF straight from the weights (no engine, no
//! sampler), for comparing with llama.cpp: per prompt the prompt ids, the top-5 log-probabilities of the first position,
//! the greedy ids and text, and the prefill / decode speed; `--mtp` feeds the multi-token-prediction head and counts how
//! often its guess is the next token.
//!
//! `GgufGreedy model.gguf cpu|metal [-n 32] [--ctx 512] [--batch 512] [--kv f16|f32] [--mtp] [--int8] MODE:prompt.txt ...`
//! MODE `ids`: comma-separated ids; `raw`: the file's text as it is; `chat` / `think`: one user message rendered with the
//! model's chat template with thinking off / on. The model is loaded once; every prompt starts at position 0.
#![forbid(unsafe_code)]

use std::sync::Arc;
use std::time::Instant;

use jllm_cpu::cpu_backend::{CpuModel, CpuOptions};
use jllm_kv::KvDtype;
use jllm_model::backend::Model;
use jllm_model::Architecture;
use jllm_tokenizer::{ChatTemplate, Message, Tokenizer};

pub fn main(args: &[String]) -> Result<(), (i32, String)> {
    if args.len() < 2 {
        return Err((1, "usage: GgufGreedy model.gguf cpu|metal [-n 32] [--ctx 512] [--batch 512] [--kv f16|f32] MODE:prompt ...".to_string()));
    }
    let file = std::path::PathBuf::from(&args[0]);
    let backend = args[1].clone();
    let mut n = 32usize;
    let mut ctx = 512usize;
    let mut batch = 512usize;
    let mut kvd = KvDtype::F16;
    let mut int8 = false;
    let mut mtp = false;
    let mut prompts: Vec<String> = Vec::new();
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "-n" => {
                i += 1;
                n = args.get(i).and_then(|s| s.parse().ok()).ok_or((1, "-n".to_string()))?;
            }
            "--ctx" => {
                i += 1;
                ctx = args.get(i).and_then(|s| s.parse().ok()).ok_or((1, "--ctx".to_string()))?;
            }
            "--batch" => {
                i += 1;
                batch = args.get(i).and_then(|s| s.parse().ok()).ok_or((1, "--batch".to_string()))?;
            }
            "--kv" => {
                i += 1;
                let v = args.get(i).cloned().ok_or((1, "--kv".to_string()))?;
                kvd = KvDtype::parse(&v).map_err(|e| (1, e.to_string()))?;
            }
            "--mtp" => mtp = true,
            "--int8" => int8 = true,
            other => prompts.push(other.to_string()),
        }
        i += 1;
    }
    if backend == "metal" {
        // The Metal Qwen3-Next backend is WP X4/X3 (not in this tree).
        let t0 = Instant::now();
        let g = jllm_model::gguf::GgufModel::open(&file).map_err(|e| (1, e.to_string()))?;
        if let Err(e) = g.tokenizer() {
            println!("no tokenizer: {e}");
        }
        println!("arch: {}", g.architecture());
        let w = g.weights().map_err(|e| (1, e.to_string()))?;
        println!("loaded in {:.1}s", t0.elapsed().as_secs_f64());
        drop(w);
        return Err((1, "Unsupported: GgufGreedy needs Qwen3NextMetalBackend (Qwen3NextMetalBackend / Qwen3NextCpuBackend — WP X4/X3)".to_string()));
    }
    if backend != "cpu" {
        return Err((1, format!("unknown backend '{backend}'")));
    }
    let t0 = Instant::now();
    let g = jllm_model::gguf::GgufModel::open(&file).map_err(|e| (1, e.to_string()))?;
    let tok: Option<Tokenizer> = match g.tokenizer() {
        Ok(t) => Some(t),
        Err(e) => {
            println!("no tokenizer: {e}");
            None
        }
    };
    let arch = g.architecture().clone();
    let Architecture::Qwen3Next(ref qarch) = arch else {
        return Err((1, format!("not a Qwen3Next model: {arch}")));
    };
    println!("arch: {arch}");
    let w = g.weights().map_err(|e| (1, e.to_string()))?;
    println!("loaded in {:.1}s", t0.elapsed().as_secs_f64());
    let threads = std::thread::available_parallelism().map_or(1, |v| v.get());
    let opts = CpuOptions { ctx, max_batch: batch, threads, kv_dtype: kvd, int8, deterministic: false };
    let model = CpuModel::new(Arc::new(w), opts).map_err(|e| (1, e.to_string()))?;
    println!("backend: {}", model.name());
    let mut slot = model.new_slot().map_err(|e| (1, e.to_string()))?;
    if mtp {
        model.enable_mtp(&mut *slot, true).map_err(|e| (1, e.to_string()))?;
    }
    for spec in &prompts {
        run(&model, &mut *slot, tok.as_ref(), qarch, spec, n, batch, mtp)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run(
    b: &CpuModel,
    slot: &mut dyn jllm_model::backend::SlotState,
    tok: Option<&Tokenizer>,
    arch: &jllm_model::qwen3next::Qwen3NextArch,
    spec: &str,
    n: usize,
    batch: usize,
    mtp: bool,
) -> Result<(), (i32, String)> {
    let colon = spec.find(':').ok_or((1, format!("prompt '{spec}' needs MODE:value")))?;
    let mode = &spec[..colon];
    let rest = &spec[colon + 1..];
    let ids: Vec<u32> = if mode == "ids" {
        rest.split(',')
            .map(|s| s.trim().parse::<i32>().map(|v| v as u32))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| (1, format!("bad prompt ids '{spec}': {e}")))?
    } else if mode == "raw" {
        let tok = tok.ok_or((1, "the model has no tokenizer".to_string()))?;
        let text = std::fs::read_to_string(rest).map_err(|e| (1, format!("{rest}: {e}")))?;
        tok.encode(&text).into_iter().map(|v| v as u32).collect()
    } else {
        let tok = tok.ok_or((1, "the model has no tokenizer".to_string()))?;
        let text = std::fs::read_to_string(rest).map_err(|e| (1, format!("{rest}: {e}")))?;
        let f = ChatTemplate::for_model_type_with(arch.core.model_type.as_str(), Some(tok)).map_err(|e| (1, e.to_string()))?;
        let msgs = [Message::new("user", text)];
        let think = mode == "think";
        let rendered = f.render(&msgs, true, think).map_err(|e| (1, e.to_string()))?;
        println!("template {} renders:\n{}", f.name(), rendered.replace('\n', "\\n"));
        f.render_tokens(tok, &msgs, true, think).map_err(|e| (1, e.to_string()))?.into_iter().map(|v| v as u32).collect()
    };
    println!("== {spec}\nprompt ids ({}): {:?}", ids.len(), ids);
    let vocab = arch.core.vocab_size;
    let mut logits = vec![0f32; vocab];
    let p0 = Instant::now();
    let mut off = 0usize;
    while off < ids.len() {
        let len = batch.min(ids.len() - off);
        let last = off + len == ids.len();
        b.forward(slot, &ids[off..off + len], off, last.then_some(&mut logits[..])).map_err(|e| (1, e.to_string()))?;
        off += len;
    }
    let prefill = p0.elapsed().as_secs_f64();
    println!("prefill {} tokens in {:.2}s = {:.1} tok/s", ids.len(), prefill, ids.len() as f64 / prefill.max(1e-9));
    top(&logits, tok, 5);
    let mut out: Vec<u32> = Vec::with_capacity(n);
    let mut pos = ids.len();
    let d0 = Instant::now();
    let (mut drafted, mut accepted) = (0usize, 0usize);
    let mut guess: Option<u32> = None;
    let mut bits = String::new();
    let mut head = vec![0f32; vocab];
    for i in 0..n {
        let next = argmax(&logits);
        if let Some(g) = guess {
            drafted += 1;
            let ok = g == next;
            if ok {
                accepted += 1;
            }
            bits.push(if ok { '1' } else { '0' });
        }
        out.push(next);
        if i + 1 < n {
            if mtp {
                b.mtp_draft(slot, next, &mut head).map_err(|e| (1, e.to_string()))?;
                guess = Some(argmax(&head));
            }
            b.forward(slot, &[next], pos, Some(&mut logits[..])).map_err(|e| (1, e.to_string()))?;
            pos += 1;
        }
    }
    if mtp {
        println!("mtp: {accepted} of {drafted} guesses were the next token: {bits}");
    }
    let decode = d0.elapsed().as_secs_f64();
    println!("decode {} tokens in {:.2}s = {:.2} tok/s", n.saturating_sub(1), decode, (n - 1).max(0) as f64 / decode.max(1e-9));
    println!("greedy ids: {out:?}");
    let text = match tok {
        Some(t) => t.decode(&out.iter().map(|&x| x as i32).collect::<Vec<_>>()).replace('\n', "\\n"),
        None => "-".to_string(),
    };
    println!("text: {text}");
    Ok(())
}

fn argmax(a: &[f32]) -> u32 {
    let mut best = 0usize;
    for i in 1..a.len() {
        if a[i] > a[best] {
            best = i;
        }
    }
    best as u32
}

/// The `k` largest logits as log-probabilities (log-softmax over the whole vocabulary).
fn top(logits: &[f32], tok: Option<&Tokenizer>, k: usize) {
    let mut max = f64::NEG_INFINITY;
    for &v in logits {
        max = max.max(f64::from(v));
    }
    let mut sum = 0f64;
    for &v in logits {
        sum += (f64::from(v) - max).exp();
    }
    let lse = max + sum.ln();
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&x, &y| logits[y].total_cmp(&logits[x]));
    let mut sb = format!("top-{k} (id logit logprob token):");
    for &i in idx.iter().take(k) {
        let piece = match tok {
            Some(t) => t.decode(&[i as i32]).replace('\n', "\\n"),
            None => "?".to_string(),
        };
        sb.push_str(&format!("\n  {i}  {:.4}  {:.4}  {piece}", logits[i], f64::from(logits[i]) - lse));
    }
    println!("{sb}");
}
