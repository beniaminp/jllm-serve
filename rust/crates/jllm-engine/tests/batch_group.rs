//! Work package E3 (`BatchGroup`) against the position-chained mock model of `tests/mock`:
//! `BatchDecodeTest`, `MixedSchedulerTest` and `MixedPassChecks` in the parts expressible without the real CPU backend,
//! plus the batched-pass logits bit-identity check on the mock.
#![allow(clippy::needless_range_loop)]
mod mock;

use jllm_base::settings::BUNDLED;
use jllm_base::Settings;
use jllm_engine::engine::batch_group::{BatchGroup, Member, MixedConfig, SlotBackend};
use jllm_engine::engine::*;
use jllm_engine::loader::ModelLoader;
use jllm_engine::sampling::SamplingParams;
use jllm_model::backend::{Backend, Model, SegmentLogits};
use jllm_model::hub::HuggingFaceHub;
use mock::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Barrier, Condvar as StdCondvar, Mutex as StdMutex};
use std::time::{Duration, Instant};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

/// The tiny committed llama GGUF (tokenizer + weights loadable through `ModelLoader`; the Java checks use
/// `models/Qwen_Qwen3-0.6B`, whose weights are not in the cache here).
fn tiny_qwen3_gguf() -> Option<PathBuf> {
    let p = fixtures().join("golden/gguf-families/llama.gguf");
    if p.is_file() {
        Some(p)
    } else {
        eprintln!("SKIPPED: BatchDecodeTest real CPU check needs {} (tiny fixture absent)", p.display());
        None
    }
}

fn settings(args: &[&str]) -> Settings {
    let mut all = vec!["run"];
    all.extend_from_slice(args);
    Settings::load_from(BUNDLED, &all, None, Path::new("/nonexistent/jllm.properties")).expect("settings")
}

fn offline_hub() -> HuggingFaceHub {
    HuggingFaceHub::with(Some("http://127.0.0.1:9"), None, 100).expect("hub")
}

fn prompt_of(n: usize, seed: i32) -> Vec<i32> {
    (0..n as i32).map(|i| 2 + (i * 7 + seed) % 26).collect()
}

fn greedy(max: i32) -> SamplingParams {
    SamplingParams::new(0.0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, 1, max, vec![]).unwrap()
}

fn run(e: &Engine, prompt: &[i32], max: i32) -> Completion {
    e.generate(prompt, &greedy(max), &mut |_| Ok(()), NEVER).unwrap()
}

fn joined(m: &Arc<MockModel>, group: &BatchGroup, reserve: usize) -> (Engine, Member) {
    let b = Backend::new(m.clone()).unwrap();
    let member = if reserve == 0 { group.join(b) } else { group.join_with_reserve(b, reserve) };
    let e = engine_from_backend(member.clone(), 0, None);
    (e, member)
}

/// Java `BatchGroup.Member.greedyPipe`: a lone member delegates to the inner backend's pipe (so a single-slot load keeps
/// pipelined decoding); once a second member joins it returns `None` and the engine runs plain decode steps.
#[test]
fn a_lone_member_gets_the_inner_greedy_pipe() {
    let mut mm = MockModel::new(Mode::Hash);
    mm.pipe = true;
    let model = Arc::new(mm);
    let group = BatchGroup::with_timing(true, 20_000_000, 2_000);
    let mut lone: SlotBackend = group.join(Backend::new(model.clone()).unwrap()).into();
    assert!(lone.greedy_pipe(VOCAB).is_some(), "a lone member delegates greedyPipe to its backend");
    let _second = group.join(Backend::new(model.clone()).unwrap());
    assert!(lone.greedy_pipe(VOCAB).is_none(), "with two members the pipe is withheld (the device lock must serialize)");
}

/// `BatchDecodeTest.run` on the mock: three slots generating at once give the greedy answers they give alone, and their
/// decode steps truly shared passes.
#[test]
fn batched_decode_gives_the_same_answers_and_counts_shared_steps() {
    let model = Arc::new(MockModel::new(Mode::Hash));
    let group = BatchGroup::with_timing(true, 20_000_000, 2_000);
    let mut engines = Vec::new();
    let mut handles = Vec::new();
    for _ in 0..3 {
        let (e, m) = joined(&model, &group, 0);
        engines.push(Arc::new(e));
        handles.push(m);
    }
    for e in &engines {
        assert!(e.is_batched(), "the slots' backends are members of a batch group");
        assert_eq!(e.batch_group().unwrap().member_count(), 3);
    }
    let prompts = [prompt_of(12, 1), prompt_of(14, 2), prompt_of(10, 3)];
    let alone: Vec<Vec<i32>> = (0..3).map(|i| run(&engines[i], &prompts[i], 24).tokens).collect();
    let stats = group.stats();
    let barrier = Arc::new(Barrier::new(3));
    let mut threads = Vec::new();
    for i in 0..3 {
        let e = engines[i].clone();
        let p = prompts[i].clone();
        let b = barrier.clone();
        threads.push(std::thread::spawn(move || {
            b.wait();
            run(&e, &p, 24).tokens
        }));
    }
    for (i, t) in threads.into_iter().enumerate() {
        let together = t.join().unwrap();
        assert_eq!(together, alone[i], "slot {i} gives the same answer alone and batched");
    }
    let after = group.stats();
    let batched = after[1] - stats[1];
    assert!(batched > 0, "decode steps were computed together ({batched} steps in shared passes, {} passes)", after[0] - stats[0]);
    drop(handles);
}

/// The equivalent of `BatchDecodeTest.int8Rows` on the mock: the lone-step logits and the shared `forward_batch` logits
/// are bit for bit equal (the mock is position-chained).
#[test]
fn forward_batch_logits_equal_lone_forward_bit_for_bit_on_the_mock() {
    let model = Arc::new(MockModel::new(Mode::Hash));
    let group = BatchGroup::new();
    let m0 = group.join(Backend::new(model.clone()).unwrap());
    let m1 = group.join(Backend::new(model.clone()).unwrap());
    let pos = 0usize;
    let mut lone0 = vec![0f32; VOCAB];
    let mut lone1 = vec![0f32; VOCAB];
    m0.with_inner(|b| b.forward(&[100], pos, Some(&mut lone0)).unwrap());
    m1.with_inner(|b| b.forward(&[200], pos, Some(&mut lone1)).unwrap());
    let mut batch0 = vec![0f32; VOCAB];
    let mut batch1 = vec![0f32; VOCAB];
    let ran = m0.with_inner(|b0| {
        m1.with_inner(|b1| {
            Backend::forward_batch(&mut [b0, b1], &[100, 200], &[pos, pos], &mut [&mut batch0[..], &mut batch1[..]])
        })
    })
    .unwrap();
    assert!(ran, "the mock implements forward_batch");
    let mut differ = 0usize;
    for r in 0..2 {
        let (lone, batched) = if r == 0 { (&lone0, &batch0) } else { (&lone1, &batch1) };
        for i in 0..VOCAB {
            differ += usize::from(lone[i].to_bits() != batched[i].to_bits());
        }
    }
    assert_eq!(differ, 0, "both rows of a batched step have their lone step's logits bit for bit");
    // and a backend that cannot batch makes forward_batch answer false, doing nothing (the Java fallback contract).
    let no_batch = Arc::new({
        let mut m = MockModel::new(Mode::Hash);
        m.forward_batch_ok = false;
        m
    });
    let g2 = BatchGroup::new();
    let a = g2.join(Backend::new(no_batch.clone()).unwrap());
    let b = g2.join(Backend::new(no_batch.clone()).unwrap());
    let mut l0 = vec![0f32; VOCAB];
    let mut l1 = vec![0f32; VOCAB];
    let refused = a
        .with_inner(|a| {
            b.with_inner(|b| {
                Backend::forward_batch(&mut [a, b], &[1, 2], &[0, 0], &mut [&mut l0[..], &mut l1[..]])
            })
        })
        .unwrap();
    assert!(!refused);
}

/// `BatchDecodeTest.int8Rows` on the real CPU backend loaded through `ModelLoader`: with `batch-int8-rows` 3 both
/// rows of a batched step have their lone step's logits bit for bit; with 0 the float multi-row kernels differ by the
/// int8 activation rounding. Also checks the loader applies the setting process-wide (`ModelLoader::batch_int8_rows`).
#[test]
fn int8_batched_rows_match_lone_steps_on_the_real_cpu_backend() {
    assert_eq!(ModelLoader::batch_int8_rows(&settings(&["--backend.cpu.batch-int8-rows", "auto"])).unwrap(), 3);
    assert_eq!(ModelLoader::batch_int8_rows(&settings(&["--backend.cpu.batch-int8-rows", "0"])).unwrap(), 0);
    assert!(ModelLoader::batch_int8_rows(&settings(&["--backend.cpu.batch-int8-rows", "65"])).is_err());
    let Some(path) = tiny_qwen3_gguf() else { return };
    let hub = offline_hub();
    let name = path.to_str().unwrap();
    for rows in ["3", "0"] {
        let st = settings(&[
            "--backend", "cpu", "--backend.ctx", "256", "--backend.batch", "16", "--backend.kv-paged", "false",
            "--engine.speculative", "off", "--backend.cpu.int8-activations", "true", "--backend.cpu.batch-int8-rows",
            rows, "--backend.threads", "2",
        ]);
        let loaded = ModelLoader::load(&st, &hub, name).unwrap_or_else(|e| panic!("rows={rows} load: {e}"));
        assert_eq!(loaded.engine().model().context_length(), 256);
        let model = loaded.engine().model().clone();
        let vocab = loaded.weights().arch.core().vocab_size;
        let mut b0 = Backend::new(model.clone()).unwrap();
        let mut b1 = Backend::new(model.clone()).unwrap();
        // establish a prompt in each slot before the measured decode rows (as BatchDecodeTest.int8Rows generates first)
        let prefill: Vec<u32> = (0..24).map(|i| 2 + (i * 7 + 3) % 120).collect();
        for b in [&mut b0, &mut b1] {
            b.forward(&prefill[..16], 0, None).unwrap();
            b.forward(&prefill[16..24], 16, None).unwrap();
        }
        let pos = 20usize;
        let mut lone0 = vec![0f32; vocab];
        let mut lone1 = vec![0f32; vocab];
        b0.forward(&[100], pos, Some(&mut lone0)).unwrap();
        b1.forward(&[200], pos + 1, Some(&mut lone1)).unwrap();
        let mut batched0 = vec![0f32; vocab];
        let mut batched1 = vec![0f32; vocab];
        let ran = {
            let mut members = [&mut b0, &mut b1];
            let mut outs: [&mut [f32]; 2] = [&mut batched0, &mut batched1];
            Backend::forward_batch(&mut members, &[100, 200], &[pos, pos + 1], &mut outs).unwrap()
        };
        assert!(ran, "rows={rows}: the real CPU model ran a batched pass");
        let mut differ = 0usize;
        for (lone, batched) in [(&lone0, &batched0), (&lone1, &batched1)] {
            for i in 0..vocab {
                differ += usize::from(lone[i].to_bits() != batched[i].to_bits());
            }
        }
        if rows == "3" {
            assert_eq!(differ, 0, "batch-int8-rows 3: both rows have their lone step's logits bit for bit ({differ} differ)");
        } else {
            assert!(differ > 0, "batch-int8-rows 0: the float multi-row kernels differ by the int8 rounding ({differ} of {} logits differ)", 2 * vocab);
        }
    }
}

/// `BatchDecodeTest.run` through `ModelLoader` on the committed tiny Qwen3 GGUF: three slots generating together give
/// the answers they give alone and their decode steps share forward passes.
#[test]
fn batch_decode_test_on_real_cpu_backend_through_the_loader() {
    let Some(path) = tiny_qwen3_gguf() else { return };
    let hub = offline_hub();
    let st = settings(&[
        "--backend", "cpu", "--backend.ctx", "256", "--backend.batch", "16", "--backend.kv-paged", "false",
        "--engine.speculative", "off", "--backend.cpu.int8-activations", "false", "--backend.threads", "2",
    ]);
    let loaded = ModelLoader::load(&st, &hub, path.to_str().unwrap()).unwrap_or_else(|e| panic!("load: {e}"));
    let e1 = loaded.engine_arc();
    let e2 = Arc::new(ModelLoader::extra_engine(&st, &loaded).unwrap_or_else(|e| panic!("extra 2: {e}")));
    let e3 = Arc::new(ModelLoader::extra_engine(&st, &loaded).unwrap_or_else(|e| panic!("extra 3: {e}")));
    let engines = [e1, e2, e3];
    for e in &engines {
        assert!(e.is_batched(), "the slots' backends are members of a batch group");
        assert_eq!(e.batch_group().unwrap().member_count(), 3);
    }
    let prompts: Vec<Vec<i32>> = ["The capital of France is", "Write a haiku about autumn leaves.", "def fibonacci(n):"]
        .iter()
        .map(|s| {
            let p = engines[0].tokenizer().encode(s);
            assert!(!p.is_empty(), "the tiny tokenizer encodes {s:?}");
            p
        })
        .collect();
    let alone: Vec<Vec<i32>> = (0..3).map(|i| run(&engines[i], &prompts[i], 24).tokens).collect();
    let group = engines[0].batch_group().unwrap();
    let before = group.stats();
    let barrier = Arc::new(Barrier::new(3));
    let mut threads = Vec::new();
    for i in 0..3 {
        let e = engines[i].clone();
        let p = prompts[i].clone();
        let b = barrier.clone();
        threads.push(std::thread::spawn(move || {
            b.wait();
            run(&e, &p, 24).tokens
        }));
    }
    for (i, t) in threads.into_iter().enumerate() {
        let together = t.join().unwrap();
        assert_eq!(together, alone[i], "slot {i} gives the same answer alone and batched");
    }
    let after = group.stats();
    assert!(
        after[1] - before[1] > 0,
        "decode steps were computed together ({} steps in {} shared passes)",
        after[1] - before[1],
        after[0] - before[0]
    );
    drop(engines);
    drop(loaded);
}

/// `AgentDefaultsTest.deviceOrder`: with `priority-order` on, an interactive request waiting later takes the device
/// before an earlier background request; with it off, first come first served. (A slow mock forward is enough to
/// observe the order; the real backend runs it through the same `BatchGroup` queue.)
#[test]
fn device_order_honours_priority_order_like_agent_defaults_test() {
    for ordered in [true, false] {
        let mm = MockModel::new(Mode::Hash);
        mm.delay_ms.store(300, Ordering::Release);
        let model = Arc::new(mm);
        let group = BatchGroup::with_timing(ordered, 20_000_000, 2_000);
        let m_run = group.join(Backend::new(model.clone()).unwrap());
        let m_bg = group.join(Backend::new(model.clone()).unwrap());
        let m_ia = group.join(Backend::new(model.clone()).unwrap());
        let e_run = Arc::new(engine_from_backend(m_run.clone(), 0, None));
        let e_bg = Arc::new(engine_from_backend(m_bg.clone(), 0, None));
        let e_ia = Arc::new(engine_from_backend(m_ia.clone(), 0, None));
        let first_call = |e: &Arc<Engine>, n: usize| {
            e.with_backend(|b| b.forward(&vec![1u32; n], 0, None)).unwrap().unwrap();
        };
        let r = e_run.clone();
        let t_run = std::thread::spawn(move || first_call(&r, 8));
        std::thread::sleep(Duration::from_millis(50));
        let b = e_bg.clone();
        let t_bg = std::thread::spawn(move || {
            let _p = jllm_engine::engine::priority::enter(Priority::Background);
            first_call(&b, 6);
        });
        std::thread::sleep(Duration::from_millis(30));
        let i = e_ia.clone();
        let t_ia = std::thread::spawn(move || first_call(&i, 4));
        t_run.join().unwrap();
        t_bg.join().unwrap();
        t_ia.join().unwrap();
        let calls = model.calls();
        let pos_of = |n: usize| calls.iter().position(|c| c.kind == "forward" && c.n == n).unwrap();
        if ordered {
            assert!(pos_of(4) < pos_of(6), "the interactive request takes the device before the background one that waited first: {calls:?}");
        } else {
            assert!(pos_of(6) < pos_of(4), "engine.priority-order=false: first come, first served: {calls:?}");
        }
    }
}

fn reset_mixed(e: &Engine, unrelated: &[i32]) {
    let _ = run(e, unrelated, 1);
    e.release_cache();
    if let Some(pool) = e.kv_pool() {
        pool.evict_all_cached();
    }
}

/// `MixedSchedulerTest.run`: a long prompt prefills in one slot while two shorter generations decode; every answer equals
/// the alone run, passes carried a chunk with riders, a cached prompt's last token batches, and a paused generation
/// resumes to the same answer.
#[test]
fn mixed_passes_give_the_same_answers_riders_and_pause_resume() {
    let mut mm = MockModel::paged(Mode::Script(vec![2]), 512);
    mm.batch = 96; // raw backend.batch + reserve; the member hides the 32-row reserve
    let model = Arc::new(mm);
    let group = BatchGroup::with_timing(true, 20_000_000, 2_000);
    group.enable_mixed(MixedConfig { budget: 0, reserve: 32, min_chunk: 16, age_promote: 10_000 * 1_000_000, background_cap: 0 });
    let mut engines = Vec::new();
    let mut members = Vec::new();
    for _ in 0..3 {
        let (e, m) = joined(&model, &group, 32);
        engines.push(Arc::new(e));
        members.push(m);
    }
    assert!(engines[0].batch_group().unwrap().mixed(), "the slots form a mixed group");
    assert!(engines[0].is_paged(), "the slots have a paged cache");
    let long: Vec<i32> = (0..250).map(|i| 2 + (i % 20)).collect();
    let prompts = [long, prompt_of(15, 7), prompt_of(18, 9)];
    assert!(prompts[0].len() > 150, "the long prompt has {} tokens (several chunks)", prompts[0].len());
    let unrelated = prompt_of(5, 99);
    let mut alone = Vec::new();
    for i in 0..3 {
        let r = run(&engines[i], &prompts[i], 32);
        alone.push((r.tokens, r.text));
        reset_mixed(&engines[i], &unrelated);
    }
    let before = group.mixed_stats();
    // the two short chats start first and are generating when the long prompt arrives
    let latch = Arc::new((StdMutex::new(0usize), StdCondvar::new()));
    let mut threads = Vec::new();
    for i in 1..3 {
        let e = engines[i].clone();
        let p = prompts[i].clone();
        let l = latch.clone();
        threads.push(std::thread::spawn(move || {
            let mut first = true;
            let r = e
                .generate(
                    &p,
                    &greedy(32),
                    &mut |_| {
                        if first {
                            first = false;
                            let (m, c) = &*l;
                            *m.lock().unwrap() += 1;
                            c.notify_all();
                        }
                        Ok(())
                    },
                    NEVER,
                )
                .unwrap();
            (r.tokens, r.text)
        }));
    }
    {
        let (m, c) = &*latch;
        let mut n = m.lock().unwrap();
        let end = Instant::now() + Duration::from_secs(5);
        while *n < 2 && Instant::now() < end {
            let (g, _) = c.wait_timeout(n, Duration::from_millis(50)).unwrap();
            n = g;
        }
        assert_eq!(*n, 2, "both short chats streamed a token");
    }
    let big_e = engines[0].clone();
    let big_p = prompts[0].clone();
    let big = std::thread::spawn(move || {
        let r = run(&big_e, &big_p, 32);
        (r.tokens, r.text)
    });
    let r1 = threads.remove(0).join().unwrap();
    let r2 = threads.remove(0).join().unwrap();
    let r0 = big.join().unwrap();
    let together = [r0, r1, r2];
    for i in 0..3 {
        assert_eq!(together[i], alone[i], "slot {i} gives the same answer alone and in mixed passes");
    }
    let after = group.mixed_stats();
    assert!(after[0] - before[0] > 0, "mixed passes carried a chunk and riders: {:?}", after);
    assert!(after[1] - before[1] > 0, "rider rows were counted: {:?}", after);
    eprintln!(
        "     mixed passes {}, rider rows {}, chunks run in parts {}",
        after[0] - before[0],
        after[1] - before[1],
        after[2] - before[2]
    );

    // the same two chats again, at once: each prompt is cached up to its last token, which is fed as a one-token forward
    // call at its offset in the prompt, batched with the other slot's step
    let barrier = Arc::new(Barrier::new(2));
    let mut again = Vec::new();
    for i in 1..3 {
        let e = engines[i].clone();
        let p = prompts[i].clone();
        let b = barrier.clone();
        again.push(std::thread::spawn(move || {
            b.wait();
            let r = run(&e, &p, 32);
            (r.tokens, r.text)
        }));
    }
    for (k, t) in again.into_iter().enumerate() {
        assert_eq!(t.join().unwrap(), alone[k + 1], "slot {}, its prompt cached up to the last token, gives the same answer", k + 1);
    }

    // pause a generation in the middle and let it go on
    model.hold.store(true, Ordering::Release);
    model.clear_calls();
    let e = engines[1].clone();
    let p = prompts[1].clone();
    let member = members[1].clone();
    let f = std::thread::spawn(move || {
        let r = run(&e, &p, 32);
        (r.tokens, r.text)
    });
    let end = Instant::now() + Duration::from_secs(5);
    while model.calls().is_empty() && Instant::now() < end {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(!model.calls().is_empty(), "the generation entered its forward pass");
    let asked = member.request_pause();
    model.hold.store(false, Ordering::Release);
    let end = Instant::now() + Duration::from_secs(5);
    while asked && !member.paused() && !f.is_finished() && Instant::now() < end {
        std::thread::sleep(Duration::from_millis(2));
    }
    let was_paused = member.paused();
    let held_while_paused = member.paged_blocks();
    std::thread::sleep(Duration::from_millis(50));
    member.resume();
    let out = f.join().unwrap();
    assert!(asked, "a slot with a paged cache can be asked to pause");
    assert!(was_paused || out == alone[1], "the generation paused between two steps (or had finished)");
    assert!(!was_paused || held_while_paused <= 1, "while paused it holds at most its partly filled block ({held_while_paused})");
    assert_eq!(out, alone[1], "the paused and resumed generation gives the answer it gives alone");
}

/// `MixedPassChecks` on the mock: three conversations run scripts of prefill chunks, decode steps and a verification run
/// alone and together through `forward_mixed`; every logits row equals the alone run's bit for bit (the mock is
/// position-chained), with the same arg max, and the alternate chunking agrees too.
#[test]
fn mixed_forward_segments_equal_the_alone_run_to_the_bit() {
    const CTX: usize = 128;
    const LEN: usize = 80;
    #[derive(Clone, Copy)]
    struct Op {
        pos: usize,
        n: usize,
        logits: bool,
        all: bool,
    }
    let op = |pos, n, logits, all| Op { pos, n, logits, all };
    let script: [Vec<Op>; 3] = [
        vec![
            op(0, 32, false, false),
            op(32, 18, true, false),
            op(50, 1, true, false),
            op(51, 1, true, false),
            op(52, 1, true, false),
            op(53, 1, true, false),
            op(54, 1, true, false),
            op(55, 1, true, false),
        ],
        vec![
            op(0, 12, true, false),
            op(12, 1, true, false),
            op(13, 1, true, false),
            op(14, 1, true, false),
            op(15, 1, true, false),
            op(16, 1, true, false),
            op(17, 1, true, false),
            op(18, 1, true, false),
        ],
        vec![
            op(0, 9, true, false),
            op(9, 3, true, true),
            op(12, 1, true, false),
            op(13, 1, true, false),
            op(14, 1, true, false),
            op(15, 1, true, false),
            op(16, 1, true, false),
            op(17, 1, true, false),
        ],
    ];
    let alt: [Vec<Op>; 3] = [
        vec![
            op(0, 50, true, false),
            op(50, 1, true, false),
            op(51, 1, true, false),
            op(52, 1, true, false),
            op(53, 1, true, false),
            op(54, 1, true, false),
            op(55, 1, true, false),
        ],
        script[1].clone(),
        vec![
            op(0, 9, true, false),
            op(9, 1, true, false),
            op(10, 1, true, false),
            op(11, 1, true, false),
            op(12, 1, true, false),
            op(13, 1, true, false),
            op(14, 1, true, false),
            op(15, 1, true, false),
            op(16, 1, true, false),
            op(17, 1, true, false),
        ],
    ];
    let vocab = VOCAB;
    let tokens: Vec<Vec<u32>> = (0..3)
        .map(|i| {
            (0..LEN)
                .map(|j| ((j * 37 + 11 * (i + 1) + i * j * 5) % vocab.min(600)) as u32)
                .collect()
        })
        .collect();
    let record = |m: &mut HashMap<i32, Vec<f32>>, conv: i32, op: Op, out: &[f32]| {
        if !op.logits {
            return;
        }
        if op.all {
            for t in 0..op.n {
                m.insert(conv * 1000 + (op.pos + t) as i32, out[t * vocab..(t + 1) * vocab].to_vec());
            }
        } else {
            m.insert(conv * 1000 + (op.pos + op.n - 1) as i32, out[..vocab].to_vec());
        }
    };
    let run_alone = |script: &[Vec<Op>; 3]| -> HashMap<i32, Vec<f32>> {
        let mut mm = MockModel::paged(Mode::Hash, 512);
        mm.batch = 96; // CTX in Java is 128; the mock's context is 1024, more than the script uses
        let model = Arc::new(mm);
        let mut all = HashMap::new();
        for i in 0..3 {
            let mut b = Backend::new(model.clone()).unwrap();
            for &o in &script[i] {
                let len = if o.logits { (if o.all { o.n } else { 1 }) * vocab } else { 0 };
                let mut out = vec![0f32; len];
                let toks = &tokens[i][o.pos..o.pos + o.n];
                if o.all {
                    b.forward_all(toks, o.pos, &mut out, vocab).unwrap();
                } else {
                    b.forward(toks, o.pos, if o.logits { Some(&mut out[..]) } else { None }).unwrap();
                }
                record(&mut all, i as i32, o, &out);
            }
        }
        let _ = CTX;
        all
    };
    let pa = run_alone(&script);
    let pb = run_alone(&alt);

    let mut mm = MockModel::paged(Mode::Hash, 512);
    mm.batch = 96;
    let model = Arc::new(mm);
    let mut backends: Vec<Option<Backend>> = (0..4).map(|_| Some(Backend::new(model.clone()).unwrap())).collect();
    let mut pt: HashMap<i32, Vec<f32>> = HashMap::new();
    let mut mixed_passes = 0usize;
    for step in 0..script[0].len() {
        let mut order: Vec<usize> = vec![0, 1, 2];
        order.sort_by_key(|&i| -(script[i][step].n as i32)); // the longest segment first
        let i0 = order[0];
        let i1 = order[1];
        let i2 = order[2];
        let o0 = script[i0][step];
        let o1 = script[i1][step];
        let o2 = script[i2][step];
        let buf_len = |o: Op| if o.logits { (if o.all { o.n } else { 1 }) * vocab } else { 0 };
        let mut out0 = vec![0f32; buf_len(o0)];
        let mut out1 = vec![0f32; buf_len(o1)];
        let mut out2 = vec![0f32; buf_len(o2)];
        {
            // take the three backends out of the vector so that three distinct &mut borrows coexist
            let mut r0 = backends[i0].take().unwrap();
            let mut r1 = backends[i1].take().unwrap();
            let mut r2 = backends[i2].take().unwrap();
            fn lg(o: Op, buf: &mut [f32], vocab: usize) -> SegmentLogits<'_> {
                if !o.logits {
                    SegmentLogits::None
                } else if o.all {
                    SegmentLogits::Rows { out: buf, stride: vocab }
                } else {
                    SegmentLogits::Last(buf)
                }
            }
            let t0 = &tokens[i0][o0.pos..o0.pos + o0.n];
            let t1 = &tokens[i1][o1.pos..o1.pos + o1.n];
            let t2 = &tokens[i2][o2.pos..o2.pos + o2.n];
            let s0 = r0.segment(t0, o0.pos, lg(o0, &mut out0, vocab));
            let s1 = r1.segment(t1, o1.pos, lg(o1, &mut out1, vocab));
            let s2 = r2.segment(t2, o2.pos, lg(o2, &mut out2, vocab));
            let ok = model.forward_mixed(&mut [s0, s1, s2]).unwrap();
            assert!(ok, "the mock backend accepts a mixed pass at step {step}");
            mixed_passes += 1;
            backends[i0] = Some(r0);
            backends[i1] = Some(r1);
            backends[i2] = Some(r2);
        }
        record(&mut pt, i0 as i32, o0, &out0);
        record(&mut pt, i1 as i32, o1, &out1);
        record(&mut pt, i2 as i32, o2, &out2);
    }
    assert_eq!(mixed_passes, 8);
    // Java MixedPassChecks' assertion: the same rows, the same arg max, the bound 1e-4 of the largest logit.
    let mut max_diff = 0f32;
    let mut scale = 0f32;
    let mut base = 0f32;
    let mut exact = 0usize;
    let argmax_of = |r: &[f32]| -> usize {
        let mut best = 0;
        for i in 1..vocab {
            if r[i] > r[best] {
                best = i;
            }
        }
        best
    };
    for (k, x) in &pa {
        let y = &pt[k];
        exact += usize::from(x == y);
        for i in 0..vocab {
            max_diff = max_diff.max((x[i] - y[i]).abs());
            scale = scale.max(x[i].abs());
        }
        assert_eq!(argmax_of(x), argmax_of(y), "arg max of row {k}");
        let z = &pb[k];
        for i in 0..vocab {
            base = base.max((x[i] - z[i]).abs());
        }
    }
    let bound = 1e-4f32 * scale + 1e-5f32;
    assert!(
        max_diff <= bound,
        "{} mixed passes of a chunk, decode rows and a verification run: max|alone-mixed| = {max_diff:e} (bound {bound:e}; alone cut differently: {base:e}), {exact} of {} rows bit-identical",
        mixed_passes,
        pa.len()
    );
    assert_eq!(exact, pa.len(), "every row is bit-identical on the position-chained mock");
}

/// `MixedSchedulerTest.speculationCheck`: prompt-lookup drafts are verified in passes shared with other slots' segments;
/// the answers equal the alone runs.
#[test]
fn mixed_passes_verify_speculative_drafts_together() {
    let mut mm = MockModel::new(Mode::Script(vec![2]));
    mm.batch = 32;
    let model = Arc::new(mm);
    let group = BatchGroup::with_timing(true, 20_000_000, 2_000);
    group.enable_mixed(MixedConfig { budget: 0, reserve: 0, min_chunk: 16, age_promote: 0, background_cap: 0 });
    let mut engines = Vec::new();
    for _ in 0..3 {
        let (e, _m) = joined(&model, &group, 0);
        let e = Arc::new(e);
        let cfg = SpeculatorConfig::new(SpeculatorMode::Ngram, 6, 3, 1, 4096).unwrap();
        assert!(e.enable_speculation(cfg, None).unwrap(), "speculation enabled");
        engines.push(e);
    }
    let prompts = vec![vec![2i32; 60]; 3];
    let alone: Vec<Completion> = (0..3).map(|i| run(&engines[i], &prompts[i], 40)).collect();
    // A fresh engine per slot: the prompt is cached up to its last token after the alone run, but the answer and the
    // verified drafts are what matters. Run the three sets concurrently.
    for i in 0..3 {
        // reset the conversation cache so the prompt is prefilled for real
        let _ = run(&engines[i], &[5, 6, 7], 1);
        engines[i].release_cache();
    }
    let before = group.mixed_stats();
    let barrier = Arc::new(Barrier::new(3));
    let mut threads = Vec::new();
    for i in 0..3 {
        let e = engines[i].clone();
        let p = prompts[i].clone();
        let b = barrier.clone();
        threads.push(std::thread::spawn(move || {
            b.wait();
            e.generate(&p, &greedy(40), &mut |_| Ok(()), NEVER)
        }));
    }
    let mut drafted = 0usize;
    for (i, t) in threads.into_iter().enumerate() {
        let r = t.join().unwrap().unwrap();
        drafted += r.stats.drafted_tokens;
        assert_eq!(r.tokens, alone[i].tokens, "speculation: slot {i} gives the same answer alone and in mixed passes");
    }
    let after = group.mixed_stats();
    eprintln!("     drafted {drafted} tokens; drafts verified in shared passes: {}", after[3] - before[3]);
    assert!(drafted > 0, "prompt-lookup speculation drafted tokens");
    assert!(after[3] > before[3], "drafts were verified in a pass shared with other slots' segments");
}

// Keep SlotBackend referenced (public adapter used by the Engine builder).
#[allow(dead_code)]
fn _adapter(_: SlotBackend) {}
