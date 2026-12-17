//! Port of `GgufGreedy.java`: greedy decoding of a Qwen3-Next / Qwen3.5 GGUF straight from the weights.
//!
//! The Java class runs `Qwen3NextCpuBackend` / `Qwen3NextMetalBackend` (C7, X4); `CpuModel::new` selects the
//! Qwen3-Next CPU backend from the architecture. This port keeps the exact command line and prints the prompt ids,
//! the top-5 log-probabilities of the first position, the greedy ids and (with `--mtp`) the MTP draft statistics.
#![forbid(unsafe_code)]

use jllm_cpu::cpu_backend::{CpuModel, CpuOptions};
use jllm_kv::KvDtype;
use jllm_model::backend::Model;
use jllm_tokenizer::chat_template::ChatTemplate;
use jllm_tokenizer::Tokenizer;
use std::sync::Arc;
use std::time::Instant;

pub fn main(args: &[String]) -> Result<(), (i32, String)> {
    if args.len() < 2 {
        return Err((1, "usage: GgufGreedy model.gguf cpu|metal [-n 32] [--ctx 512] [--batch 512] [--kv f16|f32] MODE:prompt ...".to_string()));
    }
    let file = &args[0];
    let backend = &args[1];
    let mut n = 32;
    let mut ctx = 512;
    let mut batch = 512;
    let mut kv = "f16".to_string();
    let mut mtp = false;
    let mut int8 = false;
    let mut prompts: Vec<String> = Vec::new();
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "-n" => { i += 1; n = args.get(i).and_then(|s| s.parse().ok()).ok_or((1, "-n".to_string()))?; }
            "--ctx" => { i += 1; ctx = args.get(i).and_then(|s| s.parse().ok()).ok_or((1, "--ctx".to_string()))?; }
            "--batch" => { i += 1; batch = args.get(i).and_then(|s| s.parse().ok()).ok_or((1, "--batch".to_string()))?; }
            "--kv" => { i += 1; kv = args.get(i).cloned().ok_or((1, "--kv".to_string()))?; }
            "--mtp" => mtp = true,
            "--int8" => int8 = true,
            other => prompts.push(other.to_string()),
        }
        i += 1;
    }
    let kvd = KvDtype::parse(&kv).map_err(|e| (1, e.to_string()))?;
    let t0 = Instant::now();
    let g = jllm_model::gguf::GgufModel::open(std::path::Path::new(file)).map_err(|e| (1, e.to_string()))?;
    let tok: Option<Tokenizer> = match g.tokenizer() {
        Ok(tok) => Some(tok),
        Err(e) => {
            println!("no tokenizer: {e}");
            None
        }
    };
    let arch = g.architecture().clone();
    println!("arch: {arch}");
    let w = g.weights().map_err(|e| (1, e.to_string()))?;
    println!("loaded in {:.1}s", t0.elapsed().as_secs_f64());
    let model: Arc<dyn Model> = match backend.as_str() {
        "metal" => {
            let open = jllm_metal::OpenOptions::default();
            let m = jllm_metal::Qwen3NextMetalBackend::new(Arc::new(w), ctx, batch, &open, kvd)
                .map_err(|e| (1, e.to_string()))?;
            Arc::new(m)
        }
        "cpu" => {
            let threads = std::thread::available_parallelism().map_or(1, |v| v.get());
            let opts = CpuOptions { ctx, max_batch: batch, threads, kv_dtype: kvd, int8, deterministic: false };
            let m = CpuModel::new(Arc::new(w), opts).map_err(|e| (1, e.to_string()))?;
            Arc::new(m)
        }
        other => return Err((1, format!("unknown backend '{other}'"))),
    };
    println!("backend: {}", model.name());
    let mut slot = model.new_slot().map_err(|e| (1, e.to_string()))?;
    if mtp {
        model.enable_mtp(&mut *slot, true).map_err(|e| (1, e.to_string()))?;
    }
    for spec in prompts {
        let colon = spec.find(':').ok_or((1, format!("bad prompt spec {spec}")))?;
        let mode = &spec[..colon];
        let arg = &spec[colon + 1..];
        let ids: Vec<u32> = match mode {
            "ids" => arg
                .split(',')
                .filter(|x| !x.trim().is_empty())
                .map(|x| x.trim().parse::<u32>().map_err(|e| (1, format!("bad token id {x}: {e}"))))
                .collect::<Result<Vec<_>, _>>()?,
            "raw" | "chat" | "think" => {
                let tok = tok.as_ref().ok_or((1, "no tokenizer in this GGUF file".to_string()))?;
                let text = std::fs::read_to_string(arg).map_err(|e| (1, format!("{arg}: {e}")))?;
                if mode == "raw" {
                    tok.encode(&text).into_iter().map(|x| x as u32).collect()
                } else {
                    let f = ChatTemplate::for_model_type_with(&arch.core().model_type, Some(tok))
                        .map_err(|e| (1, e.to_string()))?;
                    let msgs = [jllm_tokenizer::chat_template::Message { role: "user".into(), content: text }];
                    let think = mode == "think";
                    println!("template {} renders:\n{}", f.name(), f.render(&msgs, true, think).map_err(|e| (1, e.to_string()))?.replace('\n', "\\n"));
                    f.render_tokens(tok, &msgs, true, think).map_err(|e| (1, e.to_string()))?.into_iter().map(|x| x as u32).collect()
                }
            }
            _ => return Err((1, format!("unknown prompt mode {mode}"))),
        };
        println!("== {spec}");
        println!("prompt ids ({}): {}", ids.len(), crate::gguf_tokenize::java_int_array(&ids.iter().map(|&x| x as i32).collect::<Vec<_>>()));
        let vocab = arch.core().vocab_size;
        let mut logits = vec![0f32; vocab];
        let p0 = Instant::now();
        let mut off = 0usize;
        while off < ids.len() {
            let len = batch.min(ids.len() - off);
            let last = off + len == ids.len();
            model
                .forward(&mut *slot, &ids[off..off + len], off, if last { Some(&mut logits) } else { None })
                .map_err(|e| (1, e.to_string()))?;
            off += len;
        }
        let prefill = p0.elapsed().as_secs_f64();
        println!("prefill {} tokens in {:.2}s = {:.1} tok/s", ids.len(), prefill, ids.len() as f64 / prefill.max(1e-9));
        top(&logits, tok.as_ref(), 5);
        let mut out = Vec::with_capacity(n);
        let mut pos = ids.len();
        let mut guess: Option<u32> = None;
        let mut drafted = 0usize;
        let mut accepted = 0usize;
        let mut bits = String::new();
        let d0 = Instant::now();
        let mut head = if mtp { vec![0f32; vocab] } else { Vec::new() };
        for i in 0..n {
            let next = argmax(&logits);
            if let Some(g) = guess.take() {
                drafted += 1;
                let ok = g == next;
                accepted += usize::from(ok);
                bits.push(if ok { '1' } else { '0' });
            }
            out.push(next);
            if i + 1 < n {
                if mtp {
                    model.mtp_draft(&mut *slot, next, &mut head).map_err(|e| (1, e.to_string()))?;
                    guess = Some(argmax(&head));
                }
                model.forward(&mut *slot, &[next], pos, Some(&mut logits)).map_err(|e| (1, e.to_string()))?;
                pos += 1;
            }
        }
        if mtp {
            println!("mtp: {accepted} of {drafted} guesses were the next token: {bits}");
        }
        let decode = d0.elapsed().as_secs_f64();
        println!("decode {} tokens in {:.2}s = {:.2} tok/s", n.saturating_sub(1), decode, (n.saturating_sub(1)) as f64 / decode.max(1e-9));
        println!("greedy ids: {}", crate::gguf_tokenize::java_int_array(&out.iter().map(|&x| x as i32).collect::<Vec<_>>()));
        let text = match &tok {
            Some(t) => t.decode(&out.iter().map(|&x| x as i32).collect::<Vec<_>>()).replace('\n', "\\n"),
            None => "-".into(),
        };
        println!("text: {text}");
    }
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
            None => "?".into(),
        };
        sb.push_str(&format!("\n  {}  {:.4}  {:.4}  {}", i, logits[i], f64::from(logits[i]) - lse, piece));
    }
    println!("{sb}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_keeps_the_first_of_equal_logits() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[-1.0, -1.0, -2.0]), 0);
    }

    #[test]
    fn greedy_on_the_tiny_qwen3next_fixture() {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../fixtures/model/gguf/tiny-qwen3nextmoe.gguf");
        if !p.is_file() {
            eprintln!("SKIP: {} is missing", p.display());
            return;
        }
        let args: Vec<String> = vec![
            p.to_string_lossy().into_owned(),
            "cpu".into(),
            "-n".into(),
            "3".into(),
            "--ctx".into(),
            "64".into(),
            "--batch".into(),
            "64".into(),
            "--kv".into(),
            "f32".into(),
            "ids:1,7,42".into(),
        ];
        main(&args).expect("gguf-greedy on the tiny Qwen3-Next fixture");
    }
}
