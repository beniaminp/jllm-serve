//! Port of `GgufProfile.java`: where the time of a Qwen3.5 decode step with multi-token prediction goes.
//!
//! `gguf_profile model.gguf metal|cpu [reps]`: median of a plain single-token step, a two-token `forward_all` (the
//! verification pass, with checkpoint / rollback), the head's draft, and the passes with the head on, each over `reps`
//! repetitions after a prompt; plus prefill speed at 8 / 32 / 128 / 512 tokens (median of 3).
#![forbid(unsafe_code)]

use std::sync::Arc;
use std::time::Instant;

use jllm_cpu::cpu_backend::{CpuModel, CpuOptions};
use jllm_kv::KvDtype;
use jllm_model::backend::Model;

fn median(ns: &mut [u128]) -> f64 {
    ns.sort_unstable();
    ns[ns.len() / 2] as f64 / 1e6
}

fn argmax(a: &[f32]) -> usize {
    let mut best = 0usize;
    for i in 1..a.len() {
        if a[i] > a[best] {
            best = i;
        }
    }
    best
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        return Err("usage: gguf_profile model.gguf metal|cpu [reps]".into());
    }
    let reps: usize = if args.len() > 2 { args[2].parse().map_err(|_| format!("bad reps '{}'", args[2]))? } else { 15 };
    let g = jllm_model::gguf::GgufModel::open(std::path::Path::new(&args[0])).map_err(|e| e.to_string())?;
    let tok = g.tokenizer().map_err(|e| e.to_string())?;
    let arch = g.architecture().clone();
    if args[1] != "metal" && args[1] != "cpu" {
        return Err(format!("unknown backend '{}'", args[1]));
    }
    let vocab = arch.core().vocab_size;
    let prompt: Vec<u32> = tok
        .encode("def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    if n < 2:\n        return n\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n")
        .into_iter()
        .map(|v| v as u32)
        .collect();
    let w = g.weights().map_err(|e| e.to_string())?;
    let model: Arc<dyn Model> = if args[1] == "metal" {
        let open = jllm_metal::OpenOptions::default();
        Arc::new(jllm_metal::Qwen3NextMetalBackend::new(Arc::new(w), 1024, 512, &open, KvDtype::F32).map_err(|e| e.to_string())?)
    } else {
        let threads = std::thread::available_parallelism().map_or(1, |v| v.get());
        let opts = CpuOptions { ctx: 1024, max_batch: 512, threads, kv_dtype: KvDtype::F32, int8: false, deterministic: false };
        Arc::new(CpuModel::new(Arc::new(w), opts).map_err(|e| e.to_string())?)
    };
    let mut slot = model.new_slot().map_err(|e| e.to_string())?;
    let mut logits = vec![0f32; vocab];
    let mut rows = vec![0f32; 2 * vocab];
    for n in [8usize, 32, 128, 512] {
        let ids: Vec<u32> = (0..n).map(|i| prompt[i % prompt.len()]).collect();
        let mut t = [0u128; 3];
        for cell in &mut t {
            let t0 = Instant::now();
            model.forward(&mut *slot, &ids, 0, Some(&mut logits)).map_err(|e| e.to_string())?;
            *cell = t0.elapsed().as_nanos();
        }
        let med = median(&mut t);
        println!("prefill {n} tokens: {med:.0} ms = {:.1} tok/s", n as f64 / (med / 1e3));
    }
    for mtp in [false, true] {
        if mtp {
            model.enable_mtp(&mut *slot, true).map_err(|e| e.to_string())?;
        }
        // A fresh slot: the first loop leaves the state at the end of the prompt (position 0 restarts it).
        model.forward(&mut *slot, &prompt, 0, Some(&mut logits)).map_err(|e| e.to_string())?;
        let mut pos = prompt.len();
        let mut next = argmax(&logits);
        for _ in 0..3 {
            model.forward(&mut *slot, &[next as u32], pos, Some(&mut logits)).map_err(|e| e.to_string())?;
            pos += 1;
            next = argmax(&logits);
        }
        let mut plain = vec![0u128; reps];
        for cell in &mut plain {
            let t0 = Instant::now();
            model.forward(&mut *slot, &[next as u32], pos, Some(&mut logits)).map_err(|e| e.to_string())?;
            *cell = t0.elapsed().as_nanos();
            pos += 1;
            next = argmax(&logits);
        }
        let mut two = vec![0u128; reps];
        for cell in &mut two {
            if model.supports_rollback() {
                model.checkpoint_state(&mut *slot).map_err(|e| e.to_string())?;
            }
            let t0 = Instant::now();
            model.forward_all(&mut *slot, &[next as u32, 7], pos, &mut rows, vocab).map_err(|e| e.to_string())?;
            *cell = t0.elapsed().as_nanos();
            if model.supports_rollback() {
                model.rollback_state(&mut *slot, 1).map_err(|e| e.to_string())?;
            }
            pos += 1;
            logits.copy_from_slice(&rows[..vocab]);
            next = argmax(&logits);
        }
        let label = if mtp { "head on " } else { "head off" };
        println!(
            "{label}: plain step {:.1} ms, two-token pass (+ checkpoint, rollback) {:.1} ms",
            median(&mut plain),
            median(&mut two)
        );
        if mtp {
            let mut draft = vec![0u128; reps];
            let mut head = vec![0f32; vocab];
            for cell in &mut draft {
                let t0 = Instant::now();
                model.mtp_draft(&mut *slot, next as u32, &mut head).map_err(|e| e.to_string())?;
                *cell = t0.elapsed().as_nanos();
            }
            println!("head draft (one row + logits): {:.1} ms", median(&mut draft));
        }
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("gguf_profile: {e}");
        std::process::exit(1);
    }
}
