//! Bounded-time engine soak: the mixed scheduler, paged KV pool, four slots, concurrent normal / long-prompt /
//! cancelled / failing-sink / queued client-gone requests, all on the deterministic mock model.
//!
//! `cargo test -p jllm-engine --test soak` runs for 2 seconds by default (CI-safe). Set `JLLM_SOAK_SECONDS` (fractions
//! accepted) for another bounded run, or run the ignored 24-hour-by-default variant with `scripts/rust-soak.sh [seconds]`.
#![allow(clippy::needless_range_loop)]
mod mock;

use jllm_engine::engine::admission;
use jllm_engine::engine::batch_group::MixedConfig;
use jllm_engine::engine::*;
use jllm_engine::sampling::SamplingParams;
use jllm_model::backend::Backend;
use mock::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const MS: i64 = 1_000_000;

fn prompt_of(n: usize, seed: i32) -> Vec<i32> {
    (0..n as i32).map(|i| 2 + (i * 7 + seed) % 26).collect()
}

fn greedy(max: i32) -> SamplingParams {
    SamplingParams::new(0.0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, 1, max, vec![]).unwrap()
}

fn soak_duration(default_secs: u64) -> Duration {
    let secs = std::env::var("JLLM_SOAK_SECONDS")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(default_secs as f64);
    Duration::from_secs_f64(secs)
}

#[derive(Default, Debug)]
struct WorkerStats {
    ok: usize,
    cancelled: usize,
    sink_errors: usize,
    abandoned: usize,
    overloaded: usize,
    requests: usize,
    drafted: usize,
    accepted: usize,
    errors: Vec<String>,
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

fn expected_prefix(expected: &[i32], max: usize) -> Vec<i32> {
    expected[..expected.len().min(max)].to_vec()
}

fn run_soak(duration: Duration) {
    let mut mm = MockModel::paged(Mode::Hash, 128);
    mm.batch = 96;
    mm.record = false; // keep memory bounded for long runs
    mm.delay_ms.store(1, Ordering::SeqCst);
    let model = Arc::new(mm);
    let group = BatchGroup::with_timing(true, 5_000_000, 2_000);
    group.enable_mixed(MixedConfig { budget: 0, reserve: 16, min_chunk: 16, age_promote: 2_000 * MS, background_cap: 0 });
    let mut engines = Vec::new();
    let mut members = Vec::new();
    for _ in 0..4 {
        let backend = Backend::new(model.clone()).unwrap();
        let m = group.join_with_reserve(backend, 16);
        let e = engine_from_backend(m.clone(), 0, None);
        let cfg = SpeculatorConfig::new(SpeculatorMode::Ngram, 4, 3, 1, 4096).unwrap();
        assert!(
            e.enable_speculation_with(
                cfg,
                None,
                SpeculatorOptions { adaptive_ngram: false, adaptive_draft: false, debug: false }
            )
            .unwrap(),
            "prompt-lookup speculation enabled"
        );
        engines.push(Arc::new(e));
        members.push(m);
    }
    assert!(engines[0].batch_group().unwrap().mixed());
    let kv = engines[0].kv_pool().unwrap().clone();
    let pool = Arc::new(
        SlotPool::new(
            engines.clone(),
            Some(admission::Config { max_running: 3, preempt: true, session_max: 0, age_promote: 2_000 * MS }),
            None,
            "soak-e9",
        )
        .unwrap(),
    );

    // A small fixed prompt set (bounded prefix-tree growth for long runs): 48 shared tokens plus unique tails, and a long
    // prompt that spans several prefill chunks while other slots decode.
    let system: Vec<i32> = (0..48).map(|i| 2 + ((i * 11 + i / 3) % 24)).collect();
    let mut prompts: Vec<Vec<i32>> = (0..12)
        .map(|i| {
            let mut p = system.clone();
            p.extend(prompt_of(8 + (i % 17), 10 + i as i32));
            p
        })
        .collect();
    let mut long_prompt = system.clone();
    for k in 0..5 {
        long_prompt.extend(prompt_of(24, 100 + k));
    }
    prompts.push(long_prompt);
    let long_index = prompts.len() - 1;
    let expected: Vec<Vec<i32>> = prompts.iter().map(|p| greedy_oracle(p, 24)).collect();
    let prompts = Arc::new(prompts);
    let expected = Arc::new(expected);

    let start = Instant::now();
    let deadline = start + duration;
    let mut threads = Vec::new();
    let workers = 6usize;
    for wid in 0..workers {
        let pool = pool.clone();
        let prompts = prompts.clone();
        let expected = expected.clone();
        threads.push(std::thread::spawn(move || {
            let mut st = WorkerStats::default();
            let mut rng = Rng(0x9E37_79B9_7F4A_7C15u64 ^ ((wid as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9)));
            let mut iter = wid as u64;
            loop {
                let scenario = (iter % 8) as u32;
                iter += 1;
                let prompt_idx = if scenario == 2 {
                    long_index
                } else {
                    let mut pick_rng = Rng(rng.next());
                    (pick_rng.next() % (prompts.len() - 1) as u64) as usize
                };
                let prompt = prompts[prompt_idx].clone();
                let max: usize = match scenario {
                    2 => 4,
                    3 => 20,
                    6 => 12,
                    _ => 8,
                };
                let want = expected_prefix(&expected[prompt_idx], max);
                match scenario {
                    3 => {
                        // Cancellation: a timer sets the flag while the generation runs.
                        let priority = if wid % 2 == 0 { Priority::Interactive } else { Priority::Background };
                        match pool.pick(&prompt, None, priority, &|| false, 500) {
                            Ok(lease) => {
                                let flag = Arc::new(AtomicBool::new(false));
                                let f2 = flag.clone();
                                let timer = std::thread::spawn(move || {
                                    std::thread::sleep(Duration::from_millis(2));
                                    f2.store(true, Ordering::SeqCst);
                                });
                                let r = lease
                                    .engine()
                                    .generate(&prompt, &greedy(max as i32), &mut |_| Ok(()), &|| flag.load(Ordering::SeqCst));
                                drop(lease);
                                timer.join().unwrap();
                                st.requests += 1;
                                match r {
                                    Ok(r) => {
                                        if r.finish_reason == FinishReason::Cancelled {
                                            st.cancelled += 1;
                                        }
                                        st.drafted += r.stats.drafted_tokens;
                                        st.accepted += r.stats.accepted_tokens;
                                        if !want.starts_with(&r.tokens) {
                                            st.errors.push(format!("cancel scenario: {:?} not a prefix of {want:?}", r.tokens));
                                        }
                                    }
                                    Err(e) => st.errors.push(format!("cancel scenario: {e}")),
                                }
                            }
                            Err(EngineError::Overloaded(_)) => st.overloaded += 1,
                            Err(e) => st.errors.push(format!("cancel pick: {e}")),
                        }
                    }
                    4 => {
                        // A sink that fails (client gone) after its first write.
                        let priority = Priority::Interactive;
                        match pool.pick(&prompt, None, priority, &|| false, 500) {
                            Ok(lease) => {
                                let mut sink = |_: &str| Err(std::io::Error::other("soak sink gone"));
                                let r = lease.engine().generate(&prompt, &greedy(max as i32), &mut sink, NEVER);
                                drop(lease);
                                st.requests += 1;
                                match r {
                                    Err(EngineError::Io(_)) => st.sink_errors += 1,
                                    Ok(r) => {
                                        if !want.starts_with(&r.tokens) {
                                            st.errors.push(format!("sink scenario: wrong tokens {:?}", r.tokens));
                                        }
                                    }
                                    Err(e) => st.errors.push(format!("sink scenario: {e}")),
                                }
                            }
                            Err(EngineError::Overloaded(_)) => st.overloaded += 1,
                            Err(e) => st.errors.push(format!("sink pick: {e}")),
                        }
                    }
                    5 => {
                        // A requester that leaves while queued (or catches an idle slot before its gone flag is set).
                        let gone = Arc::new(AtomicBool::new(false));
                        let p = pool.clone();
                        let g = gone.clone();
                        let pr = prompt.clone();
                        let child = std::thread::spawn(move || {
                            match p.pick(&pr, None, Priority::Interactive, &|| g.load(Ordering::SeqCst), 0) {
                                Ok(lease) => {
                                    drop(lease);
                                    0u8
                                }
                                Err(EngineError::Abandoned) => 1,
                                Err(EngineError::Overloaded(_)) => 2,
                                Err(_) => 3,
                            }
                        });
                        std::thread::sleep(Duration::from_millis(1));
                        gone.store(true, Ordering::SeqCst);
                        match child.join().unwrap() {
                            0 => {}
                            1 => st.abandoned += 1,
                            2 => st.overloaded += 1,
                            _ => st.errors.push("gone-queued pick failed unexpectedly".into()),
                        }
                        st.requests += 1;
                    }
                    _ => {
                        let priority = if scenario == 1 { Priority::Background } else { Priority::Interactive };
                        match pool.pick(&prompt, None, priority, &|| false, 500) {
                            Ok(lease) => {
                                let r = lease.engine().generate(&prompt, &greedy(max as i32), &mut |_| Ok(()), NEVER);
                                drop(lease);
                                st.requests += 1;
                                match r {
                                    Ok(r) => {
                                        let ok = if r.tokens.len() < max && r.finish_reason != FinishReason::Stop {
                                            false
                                        } else {
                                            r.tokens == want
                                        };
                                        if !ok {
                                            st.errors.push(format!(
                                                "scenario {scenario}: tokens {:?} != {want:?} (finish {:?})",
                                                r.tokens, r.finish_reason
                                            ));
                                        } else {
                                            st.ok += 1;
                                        }
                                        st.drafted += r.stats.drafted_tokens;
                                        st.accepted += r.stats.accepted_tokens;
                                    }
                                    Err(e) => st.errors.push(format!("scenario {scenario}: {e}")),
                                }
                            }
                            Err(EngineError::Overloaded(_)) => st.overloaded += 1,
                            Err(e) => st.errors.push(format!("scenario {scenario} pick: {e}")),
                        }
                    }
                }
                if Instant::now() >= deadline {
                    break;
                }
            }
            st
        }));
    }

    let mut total = WorkerStats::default();
    for t in threads {
        let s = t.join().unwrap();
        total.ok += s.ok;
        total.cancelled += s.cancelled;
        total.sink_errors += s.sink_errors;
        total.abandoned += s.abandoned;
        total.overloaded += s.overloaded;
        total.requests += s.requests;
        total.drafted += s.drafted;
        total.accepted += s.accepted;
        total.errors.extend(s.errors);
    }
    let elapsed = start.elapsed();
    let admission = pool.admission().unwrap().stats();
    let mixed = group.mixed_stats();
    let batches = group.stats();
    let kv_stats = kv.stats();
    eprintln!(
        "engine soak {:.2}s: requests {}, ok {}, cancelled {}, sink errors {}, abandoned {}, overloaded {}; drafted {} accepted {}; \
         mixed {:?}, batches {:?}, admission {:?}, kv used {} cached {} spills {} cows {}; resident {} / {}",
        elapsed.as_secs_f64(),
        total.requests,
        total.ok,
        total.cancelled,
        total.sink_errors,
        total.abandoned,
        total.overloaded,
        total.drafted,
        total.accepted,
        mixed,
        batches,
        admission,
        kv_stats.used_blocks,
        kv_stats.cached_blocks,
        kv_stats.spills,
        kv_stats.copies_on_write,
        kv.resident_blocks(),
        kv.max_blocks(),
    );
    assert!(total.errors.is_empty(), "soak errors: {:?}", total.errors);
    assert!(total.ok > 0, "the soak served requests");
    assert!(total.requests > 0);
    assert!(total.cancelled > 0, "at least one generation was cancelled");
    assert!(total.sink_errors > 0, "at least one failing sink ended a request");
    assert_eq!(pool.busy(), 0, "every lease was released");
    let a = pool.admission().unwrap();
    assert_eq!((a.queued(), a.running_slots(), a.paused_slots()), (0, 0, 0), "the mixed queue is empty and idle");
    assert_eq!(kv_stats.used_blocks, 0, "no KV block remains pinned");
    assert!(kv.resident_blocks() <= kv.max_blocks(), "the KV pool stayed within its block budget");
    assert!(kv_stats.cached_blocks <= kv.max_blocks());
    assert!(mixed[0] > 0, "mixed passes carried chunks and riders: {mixed:?}");
    assert!(mixed[3] > 0, "speculative verification ran in mixed passes: {mixed:?}");
    pool.stop();
    drop(pool);
    drop(engines);
    drop(members);
    assert_eq!(group.member_count(), 0, "all members left the group");
}

/// Short CI soak: 2 seconds unless `JLLM_SOAK_SECONDS` overrides it.
#[test]
fn soak_mixed_workload_is_bounded_and_leak_free() {
    run_soak(soak_duration(2));
}

/// Long soak variant: 24 hours by default, or `JLLM_SOAK_SECONDS` (seconds, fractions accepted). Run with
/// `scripts/rust-soak.sh [seconds]` or `cargo test -p jllm-engine --test soak -- --ignored --nocapture`.
#[test]
#[ignore = "long soak (default 24 h): run with scripts/rust-soak.sh [seconds] or JLLM_SOAK_SECONDS=<s> -- --ignored"]
fn soak_24_hours() {
    run_soak(soak_duration(24 * 3600));
}
