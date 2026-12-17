//! Port of `PriorityBench.java`: what the request priority buys (docs/10 §10.14).
//!
//! `priority_bench [--rounds 5] [--long-tokens 1500] [settings...]` (`--model Qwen/Qwen3-0.6B`).
use jllm_base::Settings;
use jllm_engine::engine::priority::{enter, Priority};
use jllm_engine::engine::{ChoiceSink, Completion, Decoding, Engine};
use jllm_engine::loader::ModelLoader;
use jllm_engine::sampling::{SamplingParams, SplittableRandom};
use jllm_engine::settings::SettingsExt;
use jllm_tokenizer::Message;
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

struct FirstSink {
    start: Instant,
    first_ms: Arc<AtomicU64>,
}
impl ChoiceSink for FirstSink {
    fn text(&mut self, _index: usize, _text: &str) -> io::Result<()> {
        let ms = self.start.elapsed().as_micros() as u64;
        let _ = self.first_ms.compare_exchange(0, ms + 1, Ordering::SeqCst, Ordering::SeqCst);
        Ok(())
    }
    fn done(&mut self, _index: usize, _r: &Completion) -> io::Result<()> {
        Ok(())
    }
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[s.len() / 2]
}

fn min(v: &[f64]) -> f64 {
    v.iter().copied().fold(f64::INFINITY, f64::min)
}

fn max(v: &[f64]) -> f64 {
    v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

fn filler(rnd: &mut SplittableRandom, tokens: usize) -> String {
    let words = ["engine", "kernel", "buffer", "token", "cache", "matrix", "shader", "thread", "layer", "weight", "vector", "memory"];
    let mut sb = format!("Notes {}: ", rnd.next_int_bounded(1_000_000));
    for _ in 0..tokens {
        sb.push_str(words[rnd.next_int_bounded(words.len() as i32) as usize]);
        sb.push(' ');
    }
    sb
}

fn warm(a: &jllm_engine::engine::Engine, b: &jllm_engine::engine::Engine, st: &Settings) -> Result<(), String> {
    let p = st.sampling().map_err(|e| e.to_string())?.with_max_tokens(8);
    for e in [a, b] {
        let prompt = e
            .render_chat(&[Message::new("user", format!("Warm up {}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0)))], false, None)
            .map_err(|e| e.to_string())?;
        e.generate_choices(&prompt, &p, &Decoding::none(), 1, None, &|| false).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("priority_bench: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut rounds = 5usize;
    let mut long_tokens = 1500usize;
    let mut rest: Vec<String> = Vec::new();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--rounds" => {
                i += 1;
                rounds = args.get(i).and_then(|s| s.parse().ok()).ok_or("--rounds")?;
            }
            "--long-tokens" => {
                i += 1;
                long_tokens = args.get(i).and_then(|s| s.parse().ok()).ok_or("--long-tokens")?;
            }
            other => rest.push(other.to_string()),
        }
        i += 1;
    }
    if !rest.iter().any(|x| x == "--ctx") {
        rest.push("--ctx".into());
        rest.push("4096".into());
    }
    rest.extend(["--temp".into(), "0".into(), "--engine.speculative".into(), "off".into()]);
    let st = Settings::load(&rest).map_err(|e| e.to_string())?;
    let hub = ModelLoader::hub(&st).map_err(|e| e.to_string())?;
    let repo = st.get("model.repo").map_err(|e| e.to_string())?.to_string();
    let l = ModelLoader::load_slots(&st, &hub, &repo, 2).map_err(|e| e.to_string())?;
    let slot_b = ModelLoader::extra_engine(&st, &l).map_err(|e| e.to_string())?;
    let slot_a = l.engine();
    println!(
        "PRIO model={} backend={} priority-order={} long prompt ~{} tokens rounds={}",
        repo,
        slot_a.model().name(),
        st.get("engine.priority-order").map_err(|e| e.to_string())?,
        long_tokens,
        rounds
    );
    let mut rnd = SplittableRandom::new(1);
    let job_params: SamplingParams = st.sampling().map_err(|e| e.to_string())?.with_max_tokens(96);
    let quick_params: SamplingParams = st.sampling().map_err(|e| e.to_string())?.with_max_tokens(24);
    warm(slot_a, &slot_b, &st)?;
    for job in [Priority::Background, Priority::Interactive] {
        let mut first = vec![0f64; rounds];
        let mut total = vec![0f64; rounds];
        let mut job_total = vec![0f64; rounds];
        for r in 0..rounds {
            let long_prompt = slot_a
                .render_chat(
                    &[Message::new("user", format!("{}\n\nSummarize the text above in one paragraph.", filler(&mut rnd, long_tokens)))],
                    false,
                    None,
                )
                .map_err(|e| e.to_string())?;
            let quick = slot_b
                .render_chat(
                    &[Message::new("user", format!("Say hello in five words, run {}.", rnd.next_int_bounded(1_000_000)))],
                    false,
                    None,
                )
                .map_err(|e| e.to_string())?;
            let job_ms = Arc::new(AtomicU64::new(0));
            let first_us = Arc::new(AtomicU64::new(0));
            let total_ms = Arc::new(AtomicU64::new(0));
            let quick_ms = Arc::new(AtomicU64::new(0));
            std::thread::scope(|s| {
                let job_ms = job_ms.clone();
                let long_prompt = &long_prompt;
                let job_params = &job_params;
                let a = s.spawn(move || {
                    let _scope = enter(job);
                    let t0 = Instant::now();
                    let d = Decoding::none().with_priority(job);
                    let _ = slot_a.generate_choices(long_prompt, job_params, &d, 1, None, &|| false);
                    job_ms.store(t0.elapsed().as_micros() as u64 + 1, Ordering::SeqCst);
                });
                let first_us = first_us.clone();
                let total_ms = total_ms.clone();
                let quick_ms = quick_ms.clone();
                let quick = &quick;
                let quick_params = &quick_params;
                let slot_b_ref: &Engine = &slot_b;
                let b = s.spawn(move || {
                    let _scope = enter(Priority::Interactive);
                    let d = Decoding::none().with_priority(Priority::Interactive);
                    let start = Instant::now();
                    let mut sink = FirstSink { start, first_ms: first_us.clone() };
                    let _ = slot_b_ref.generate_choices(quick, quick_params, &d, 1, Some(&mut sink), &|| false);
                    total_ms.store(start.elapsed().as_micros() as u64 + 1, Ordering::SeqCst);
                    quick_ms.store(start.elapsed().as_micros() as u64 + 1, Ordering::SeqCst);
                });
                std::thread::sleep(Duration::from_millis(150));
                let _ = b.join();
                let _ = a.join();
            });
            first[r] = (first_us.load(Ordering::SeqCst).saturating_sub(1)) as f64 / 1000.0;
            total[r] = (total_ms.load(Ordering::SeqCst).saturating_sub(1)) as f64 / 1000.0;
            job_total[r] = (job_ms.load(Ordering::SeqCst).saturating_sub(1)) as f64 / 1000.0;
            let _ = &quick_ms;
        }
        println!(
            "PRIO job={} interactive request: first token {:.0} ms (min {:.0}, max {:.0}), whole request {:.0} ms; the job took {:.0} ms",
            match job {
                Priority::Background => "background",
                Priority::Interactive => "interactive",
            },
            median(&first),
            min(&first),
            max(&first),
            median(&total),
            median(&job_total)
        );
    }
    Ok(())
}
