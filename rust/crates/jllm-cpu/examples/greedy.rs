//! Greedy decoding of a GGUF model on the dense CPU backend (`cpu_backend::CpuModel`).
//!
//! ```text
//! cargo run --release -p jllm-cpu --example greedy -- <file.gguf> <token ids...> [--n=16] [--threads=4] [--ctx=N]
//!     [--kv=f32|f16|q8|q4] [--int8=true|false] [--top] [--native]
//! ```
//!
//! Prefills the prompt ids, then generates `--n` tokens by argmax. The generated ids go to stdout (space separated), the
//! text they decode to (through the file's own tokenizer, when it has one) on the next line. Timings and the model's name go
//! to stderr: prefill time, decode time and decode tokens per second. `--top` also prints the top-10 logits of the first
//! generated position. `--native` reads every weight in place (no requantization at load); by default the CPU backend's
//! requantize list applies (Q5_1, Q3_K, F16 and BF16 become Q8_0), as the engine does.

use std::sync::Arc;
use std::time::Instant;

use jllm_cpu::cpu_backend::{CpuModel, CpuOptions};
use jllm_formats::codec::RequantizePolicy;
use jllm_kv::KvDtype;
use jllm_model::backend::Model;
use jllm_model::gguf::GgufModel;

struct Args {
    file: String,
    ids: Vec<u32>,
    n: usize,
    threads: usize,
    ctx: Option<usize>,
    kv: KvDtype,
    int8: bool,
    top: bool,
    native: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args { file: String::new(), ids: Vec::new(), n: 16, threads: 4, ctx: None, kv: KvDtype::F32, int8: true, top: false, native: false };
    let mut it = std::env::args().skip(1);
    args.file = it.next().ok_or("usage: greedy <file.gguf> <token ids...> [options]")?;
    for a in it {
        if let Some(v) = a.strip_prefix("--n=") {
            args.n = v.parse().map_err(|_| format!("--n: {v}"))?;
        } else if let Some(v) = a.strip_prefix("--threads=") {
            args.threads = v.parse().map_err(|_| format!("--threads: {v}"))?;
        } else if let Some(v) = a.strip_prefix("--ctx=") {
            args.ctx = Some(v.parse().map_err(|_| format!("--ctx: {v}"))?);
        } else if let Some(v) = a.strip_prefix("--kv=") {
            args.kv = KvDtype::parse(v).map_err(|e| e.to_string())?;
        } else if let Some(v) = a.strip_prefix("--int8=") {
            args.int8 = v.parse().map_err(|_| format!("--int8: {v}"))?;
        } else if a == "--top" {
            args.top = true;
        } else if a == "--native" {
            args.native = true;
        } else if a.starts_with("--") {
            return Err(format!("unknown option {a}"));
        } else {
            args.ids.push(a.parse().map_err(|_| format!("not a token id: {a}"))?);
        }
    }
    if args.ids.is_empty() || args.n == 0 {
        return Err("give at least one prompt token id and --n >= 1".into());
    }
    Ok(args)
}

fn argmax(l: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in l.iter().enumerate() {
        if v > l[best] {
            best = i;
        }
    }
    best as u32
}

fn run() -> Result<(), String> {
    let a = parse_args()?;
    let mut gm = GgufModel::open_with(
        std::path::Path::new(&a.file),
        if a.native { RequantizePolicy::from_property(Some("none")).map_err(|e| e.to_string())? } else { RequantizePolicy::default() },
    )
    .map_err(|e| e.to_string())?;
    if !a.native {
        gm.for_backend(true);
    }
    let weights = gm.weights().map_err(|e| e.to_string())?;
    let vocab = weights.arch.core().vocab_size;
    let ctx = a.ctx.unwrap_or(a.ids.len() + a.n);
    let opts = CpuOptions { ctx, max_batch: 64, threads: a.threads, kv_dtype: a.kv, int8: a.int8, deterministic: false };
    let model = CpuModel::new(Arc::new(weights), opts).map_err(|e| e.to_string())?;
    eprintln!("{} ({}): {}", model.name(), gm.describe(), a.file);

    let mut slot = model.new_slot().map_err(|e| e.to_string())?;
    let mut logits = vec![0f32; vocab];
    let t0 = Instant::now();
    let mb = model.options().max_batch;
    let mut pos = 0;
    for chunk in a.ids.chunks(mb) {
        let last = pos + chunk.len() == a.ids.len();
        model.forward(&mut *slot, chunk, pos, if last { Some(&mut logits[..]) } else { None }).map_err(|e| e.to_string())?;
        pos += chunk.len();
    }
    let prefill = t0.elapsed();
    if a.top {
        let mut idx: Vec<usize> = (0..vocab).collect();
        idx.sort_by(|&x, &y| logits[y].partial_cmp(&logits[x]).unwrap());
        let tok = gm.tokenizer().ok();
        for &i in &idx[..10] {
            let text = tok.as_ref().map(|t| t.decode(&[i as i32])).unwrap_or_default();
            eprintln!("top {i:>7} {:>12.6} {text:?}", logits[i]);
        }
    }

    let mut generated = Vec::with_capacity(a.n);
    let mut next = argmax(&logits);
    let t1 = Instant::now();
    for step in 0..a.n {
        generated.push(next);
        if step + 1 == a.n {
            break;
        }
        model.forward(&mut *slot, &[next], pos, Some(&mut logits[..])).map_err(|e| e.to_string())?;
        pos += 1;
        next = argmax(&logits);
    }
    let decode = t1.elapsed();
    eprintln!(
        "prefill {} tokens in {:.3} s; decode {} tokens in {:.3} s = {:.2} tokens/s",
        a.ids.len(),
        prefill.as_secs_f64(),
        a.n - 1,
        decode.as_secs_f64(),
        (a.n - 1) as f64 / decode.as_secs_f64().max(1e-9)
    );

    println!("{}", generated.iter().map(u32::to_string).collect::<Vec<_>>().join(" "));
    if let Ok(tok) = gm.tokenizer() {
        let ids: Vec<i32> = generated.iter().map(|&x| x as i32).collect();
        println!("{}", tok.decode(&ids));
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("greedy: {e}");
        std::process::exit(1);
    }
}
