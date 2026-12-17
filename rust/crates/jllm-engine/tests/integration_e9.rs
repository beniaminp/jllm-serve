//! Work package E9: integration, concurrency, cancellation, scheduling and KV-pool stress for the engine.
//!
//! These are the engine-level acceptance checks of E9 on the deterministic position-chained mock model (`tests/mock`):
//! several slots under the slots and mixed schedulers give every request its alone answer, queue timeouts return the
//! overloaded error, clients that leave while queued are dropped, interactive requests overtake background ones and can
//! preempt a real paged/mixed member, cancellation keeps the prefill progress of an agent retry, the paged KV pool shares
//! published blocks and forks under concurrency, and speculative verification rides in mixed passes. The bounded-time
//! soak lives in `tests/soak.rs`.
#![allow(clippy::needless_range_loop)]
mod mock;

use jllm_engine::engine::admission;
use jllm_engine::engine::batch_group::MixedConfig;
use jllm_engine::engine::*;
use jllm_engine::sampling::SamplingParams;
use jllm_model::backend::Backend;
use mock::*;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant};

const MS: i64 = 1_000_000;

fn prompt_of(n: usize, seed: i32) -> Vec<i32> {
    (0..n as i32).map(|i| 2 + (i * 7 + seed) % 26).collect()
}

fn greedy(max: i32) -> SamplingParams {
    SamplingParams::new(0.0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, 1, max, vec![]).unwrap()
}

fn wait_until(what: &str, ms: u64, mut f: impl FnMut() -> bool) {
    let t0 = Instant::now();
    while !f() {
        assert!(t0.elapsed() < Duration::from_millis(ms), "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn generate(e: &Engine, prompt: &[i32], max: i32) -> Completion {
    e.generate(prompt, &greedy(max), &mut |_| Ok(()), NEVER).unwrap()
}

fn mixed_group(model: &Arc<MockModel>, slots: usize, reserve: usize) -> (BatchGroup, Vec<Arc<Engine>>, Vec<Member>) {
    let group = BatchGroup::with_timing(true, 20_000_000, 2_000);
    group.enable_mixed(MixedConfig { budget: 0, reserve: reserve as i32, min_chunk: 16, age_promote: 0, background_cap: 0 });
    let mut engines = Vec::new();
    let mut members = Vec::new();
    for _ in 0..slots {
        let backend = Backend::new(model.clone()).unwrap();
        let m = if reserve == 0 { group.join(backend) } else { group.join_with_reserve(backend, reserve) };
        let e = engine_from_backend(m.clone(), 0, None);
        engines.push(Arc::new(e));
        members.push(m);
    }
    (group, engines, members)
}

/// The slots scheduler: 12 concurrent requests over 4 slots (a shared 6-block system prompt plus unique tails), reporting
/// every oracle answer, using every slot, sharing decode steps and releasing every used block afterwards.
#[test]
fn slots_scheduler_serves_concurrent_chat_and_completion_workloads() {
    let mut mm = MockModel::paged(Mode::Hash, 128);
    mm.batch = 96;
    let model = Arc::new(mm);
    let group = BatchGroup::with_timing(true, 20_000_000, 2_000);
    let mut engines = Vec::new();
    let mut members = Vec::new();
    for _ in 0..4 {
        let backend = Backend::new(model.clone()).unwrap();
        let m = group.join(backend);
        let e = engine_from_backend(m.clone(), 0, None);
        engines.push(Arc::new(e));
        members.push(m);
    }
    assert!(engines[0].is_batched() && engines[0].is_paged());
    let pool = Arc::new(SlotPool::new(engines.clone(), None, None, "slots-e9").unwrap());
    let kv = engines[0].kv_pool().unwrap().clone();
    assert!(pool.admission().is_none(), "the slots scheduler has no mixed queue");
    assert_eq!((pool.size(), pool.busy()), (4, 0));

    // 96 tokens = 6 blocks shared by every request, plus a unique tail
    let system: Vec<i32> = (0..96).map(|i| 2 + ((i * 17 + i / 5) % 24)).collect();
    let prompts: Vec<Vec<i32>> = (0..12)
        .map(|i| {
            let mut p = system.clone();
            p.extend(prompt_of(16 + (i % 5), i as i32));
            p
        })
        .collect();
    let expected: Vec<Vec<i32>> = prompts.iter().map(|p| greedy_oracle(p, 10)).collect();
    let slots_used = Arc::new(AtomicU64::new(0));
    let max_cached = Arc::new(AtomicUsize::new(0));
    let picked = Arc::new(AtomicUsize::new(0));
    let errors = Arc::new(Mutex::new(Vec::<String>::new()));
    let barrier = Arc::new(Barrier::new(prompts.len()));
    // Hold the first forward of every slot so the requests are in flight together before any completes.
    model.hold.store(true, Ordering::SeqCst);
    let mut threads = Vec::new();
    for (i, prompt) in prompts.into_iter().enumerate() {
        let pool = pool.clone();
        let barrier = barrier.clone();
        let slots_used = slots_used.clone();
        let max_cached = max_cached.clone();
        let picked = picked.clone();
        let errors = errors.clone();
        let want = expected[i].clone();
        threads.push(std::thread::spawn(move || {
            barrier.wait();
            let lease = match pool.pick(&prompt, None, Priority::Interactive, &|| false, 0) {
                Ok(l) => l,
                Err(e) => {
                    errors.lock().unwrap().push(format!("slot request {i}: {e}"));
                    picked.fetch_add(1, Ordering::SeqCst);
                    return;
                }
            };
            slots_used.fetch_or(1 << lease.index(), Ordering::SeqCst);
            picked.fetch_add(1, Ordering::SeqCst);
            let r = lease.engine().generate(&prompt, &greedy(10), &mut |_| Ok(()), NEVER);
            drop(lease);
            match r {
                Ok(r) => {
                    max_cached.fetch_max(r.stats.cached_tokens, Ordering::SeqCst);
                    if r.tokens != want {
                        errors.lock().unwrap().push(format!("slot request {i}: tokens {:?} != oracle {want:?}", r.tokens));
                    }
                }
                Err(e) => errors.lock().unwrap().push(format!("slot request {i}: {e}")),
            }
        }));
    }
    wait_until("all 12 requests to reserve a lease", 2_000, || picked.load(Ordering::SeqCst) == 12);
    model.hold.store(false, Ordering::SeqCst);
    for t in threads {
        t.join().unwrap();
    }
    let errs = errors.lock().unwrap().clone();
    assert!(errs.is_empty(), "concurrent slots errors: {errs:?}");
    assert_eq!(slots_used.load(Ordering::SeqCst), 0b1111, "all four slots were used");
    assert!(max_cached.load(Ordering::SeqCst) >= 80, "a request reused the shared system prompt ({} cached tokens)", max_cached.load(Ordering::SeqCst));
    let batch_stats = group.stats();
    assert!(batch_stats[1] > 0, "concurrent decode steps shared forward passes: {batch_stats:?}");
    assert_eq!((pool.busy(), kv.stats().used_blocks), (0, kv.stats().used_blocks), "all leases are released");
    let before_release = kv.stats();
    assert!(before_release.used_blocks <= kv.max_blocks());
    assert!(pool.release_idle(0), "idle slots give their blocks back");
    let after = kv.stats();
    assert_eq!(after.used_blocks, 0, "no blocks stay pinned after the workload");
    assert!(after.cached_blocks > 0, "the conversations stay cached in the prefix tree");
    assert!(kv.resident_blocks() <= kv.max_blocks());
    pool.stop();
    assert!(pool.stopped());
    drop(pool);
    drop(engines);
    drop(members);
    assert_eq!(group.member_count(), 0, "members leave the group when the engines drop");
}

/// Mixed scheduler overload: two busy slots give a third request the overloaded error after its queue timeout, and a
/// client that leaves while queued is dropped with Abandoned.
#[test]
fn mixed_queue_timeout_returns_overloaded_and_client_gone_is_abandoned() {
    let mut mm = MockModel::paged(Mode::Script(vec![2]), 128);
    mm.batch = 96;
    let model = Arc::new(mm);
    let (_group, engines, members) = mixed_group(&model, 2, 16);
    assert!(engines[0].batch_group().unwrap().mixed());
    let pool = Arc::new(
        SlotPool::new(
            engines.clone(),
            Some(admission::Config { max_running: 0, preempt: true, session_max: 0, age_promote: 10_000 * MS }),
            None,
            "mixed-e9",
        )
        .unwrap(),
    );
    // Hold the first forward of both slots so they are busy while the waiters queue.
    model.hold.store(true, Ordering::SeqCst);
    let mut busy = Vec::new();
    for i in 0..2 {
        let pool = pool.clone();
        busy.push(std::thread::spawn(move || {
            let p = prompt_of(20, i);
            let lease = pool.pick(&p, None, Priority::Interactive, &|| false, 0).unwrap();
            let r = lease.engine().generate(&p, &greedy(20), &mut |_| Ok(()), NEVER).unwrap();
            drop(lease);
            r.tokens
        }));
    }
    wait_until("both mixed slots busy", 2_000, || pool.busy() == 2 && pool.admission().unwrap().running_slots() == 2);
    let t0 = Instant::now();
    let err = pool.pick(&prompt_of(5, 9), None, Priority::Interactive, &|| false, 120).unwrap_err();
    let waited = t0.elapsed();
    match &err {
        EngineError::Overloaded(m) => assert_eq!(
            m, "all 2 slots of mixed-e9 stayed busy for 120 ms (server.queue-timeout-ms)",
            "the 503 message"
        ),
        other => panic!("expected Overloaded, got {other}"),
    }
    assert!(waited >= Duration::from_millis(110), "waited the queue timeout: {waited:?}");

    // A queued client that disconnects is dropped quickly and holds no place in line.
    let gone = Arc::new(AtomicBool::new(false));
    let p = pool.clone();
    let g = gone.clone();
    let waiter = std::thread::spawn(move || {
        let t0 = Instant::now();
        let r = p.pick(&prompt_of(5, 10), None, Priority::Interactive, &|| g.load(Ordering::SeqCst), 0);
        (r.map(|_| ()), t0.elapsed())
    });
    wait_until("the queued request", 2_000, || pool.admission().unwrap().queued() == 1);
    gone.store(true, Ordering::SeqCst);
    let (res, elapsed) = waiter.join().unwrap();
    assert!(matches!(res, Err(EngineError::Abandoned)), "unexpected {res:?}");
    assert!(elapsed < Duration::from_millis(500), "the abandoned waiter woke in {elapsed:?}");
    assert_eq!(pool.admission().unwrap().queued(), 0);
    let stats = pool.admission().unwrap().stats();
    assert!(stats[3] >= 2, "both the timed-out and the gone waiter were abandoned: {stats:?}");

    model.hold.store(false, Ordering::SeqCst);
    for t in busy {
        assert_eq!(t.join().unwrap(), vec![2; 20], "the busy requests finish unaffected");
    }
    assert_eq!((pool.busy(), pool.admission().unwrap().queued()), (0, 0));
    assert_eq!(pool.admission().unwrap().running_slots(), 0);
    pool.stop();
    drop(engines);
    drop(members);
}

/// Engine prioritisation: with one running place, a waiting interactive request overtakes an older background request;
/// with preemption on, an interactive request pauses a running paged/mixed background member and the resumed member
/// finishes with the same answer.
#[test]
fn mixed_priority_order_and_real_preemption() {
    // 1. Priority order, no preemption.
    let model = Arc::new({
        let mut m = MockModel::paged(Mode::Script(vec![2]), 128);
        m.batch = 32;
        m
    });
    let (group, engines, members) = mixed_group(&model, 2, 0);
    let pool = Arc::new(
        SlotPool::new(
            engines.clone(),
            Some(admission::Config { max_running: 1, preempt: false, session_max: 0, age_promote: 0 }),
            None,
            "priority-e9",
        )
        .unwrap(),
    );
    let holder = pool.pick(&prompt_of(8, 0), None, Priority::Interactive, &|| false, 0).unwrap();
    let (order_tx, order_rx) = mpsc::channel::<&'static str>();
    let (rel_bg_tx, rel_bg_rx) = mpsc::channel::<()>();
    let (rel_ia_tx, rel_ia_rx) = mpsc::channel::<()>();
    let p = pool.clone();
    let tx = order_tx.clone();
    let bg = std::thread::spawn(move || -> std::result::Result<(), String> {
        let lease = p
            .pick(&prompt_of(6, 1), None, Priority::Background, &|| false, 0)
            .map_err(|e| e.to_string())?;
        tx.send("bg").unwrap();
        let _ = rel_bg_rx.recv();
        drop(lease);
        Ok(())
    });
    wait_until("the background request queued", 2_000, || pool.admission().unwrap().queued() == 1);
    let p = pool.clone();
    let tx = order_tx.clone();
    let ia = std::thread::spawn(move || -> std::result::Result<(), String> {
        let lease = p
            .pick(&prompt_of(6, 2), None, Priority::Interactive, &|| false, 0)
            .map_err(|e| e.to_string())?;
        tx.send("ia").unwrap();
        let _ = rel_ia_rx.recv();
        drop(lease);
        Ok(())
    });
    wait_until("both waiters queued", 2_000, || pool.admission().unwrap().queued() == 2);
    drop(holder);
    let first = order_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(first, "ia", "the interactive request overtakes the older background one");
    assert!(
        order_rx.recv_timeout(Duration::from_millis(80)).is_err(),
        "the background request waits while the interactive lease is held"
    );
    rel_ia_tx.send(()).unwrap();
    assert_eq!(order_rx.recv_timeout(Duration::from_secs(2)).unwrap(), "bg", "the background request follows");
    rel_bg_tx.send(()).unwrap();
    ia.join().unwrap().unwrap();
    bg.join().unwrap().unwrap();
    let stats = pool.admission().unwrap().stats();
    assert_eq!(stats[1], 0, "no preemption with preempt off: {stats:?}");
    assert_eq!(pool.admission().unwrap().queued(), 0);
    assert_eq!(pool.busy(), 0);
    pool.stop();
    drop(pool);
    drop(engines);
    drop(members);
    assert_eq!(group.member_count(), 0);

    // 2. Real preemption of a running background member of the mixed group.
    let model = Arc::new({
        let mut m = MockModel::paged(Mode::Script(vec![2]), 128);
        m.batch = 32;
        m.delay_ms.store(5, Ordering::SeqCst);
        m
    });
    let (group, engines, members) = mixed_group(&model, 2, 0);
    let pool = Arc::new(
        SlotPool::new(
            engines.clone(),
            Some(admission::Config { max_running: 1, preempt: true, session_max: 0, age_promote: 0 }),
            None,
            "preempt-e9",
        )
        .unwrap(),
    );
    let p = pool.clone();
    let bg = std::thread::spawn(move || {
        let prompt = prompt_of(16, 3);
        let lease = p.pick(&prompt, None, Priority::Background, &|| false, 0).unwrap();
        let r = lease.engine().generate(&prompt, &greedy(120), &mut |_| Ok(()), NEVER).unwrap();
        drop(lease);
        r
    });
    wait_until("the background member in its first pass", 2_000, || !model.calls().is_empty() && pool.busy() == 1);
    let p = pool.clone();
    let ia = std::thread::spawn(move || {
        let prompt = prompt_of(6, 4);
        let lease = p
            .pick(&prompt, None, Priority::Interactive, &|| false, 2_000)
            .expect("the interactive request is granted after the background member pauses");
        let r = lease.engine().generate(&prompt, &greedy(4), &mut |_| Ok(()), NEVER).unwrap();
        drop(lease);
        r
    });
    let ir = ia.join().unwrap();
    assert_eq!(ir.tokens, vec![2; 4], "the interactive request finished while the background one was paused");
    let br = bg.join().unwrap();
    assert_eq!(br.tokens, vec![2; 120], "the paused and resumed member gives its full answer");
    let stats = pool.admission().unwrap().stats();
    assert!(stats[1] >= 1, "a background slot was preempted: {stats:?}");
    assert!(stats[2] >= 1, "the paused slot was resumed: {stats:?}");
    assert_eq!((pool.admission().unwrap().paused_slots(), pool.admission().unwrap().running_slots()), (0, 0));
    assert_eq!(pool.admission().unwrap().queued(), 0);
    assert_eq!(pool.busy(), 0);
    assert!(members[0].group().mixed());
    pool.stop();
    drop(pool);
    drop(engines);
    drop(members);
    assert_eq!(group.member_count(), 0);
}

/// Cancellation: mid-prefill keeps the fed prefix for the agent's retry, mid-decode stops within the token, a request
/// cancelled before starting does not invalidate the cache, and a client-gone sink error clears the cache and recovers.
#[test]
fn cancellation_mid_prefill_mid_decode_and_failing_sink() {
    // Mid-prefill cancellation, held in the first chunk.
    let model = Arc::new(MockModel::new(Mode::Script(vec![2])));
    let e = Arc::new(engine(&model));
    let prompt = prompt_of(64, 1);
    let cancelled = Arc::new(AtomicBool::new(false));
    model.hold.store(true, Ordering::SeqCst);
    let (e2, p2, c2) = (e.clone(), prompt.clone(), cancelled.clone());
    let t = std::thread::spawn(move || {
        let mut sink = |_: &str| Ok(());
        e2.generate(&p2, &greedy(10), &mut sink, &|| c2.load(Ordering::SeqCst))
    });
    wait_until("the first prefill chunk to enter forward", 2_000, || !model.calls().is_empty());
    cancelled.store(true, Ordering::SeqCst);
    model.hold.store(false, Ordering::SeqCst);
    let r = t.join().unwrap().unwrap();
    assert_eq!(r.finish_reason, FinishReason::Cancelled);
    assert!(r.tokens.is_empty());
    let kept = e.cached_length();
    assert!(kept > 0 && kept < prompt.len(), "prefill cancellation kept {kept} of {} tokens", prompt.len());
    assert_eq!(e.cached_tokens(), prompt[..kept].to_vec());
    // the retry continues from the kept prefix
    let mut retry = prompt.clone();
    retry.extend(prompt_of(4, 9));
    let r2 = generate(&e, &retry, 5);
    assert_eq!(r2.tokens, vec![2; 5]);
    assert_eq!(r2.stats.cached_tokens, kept, "the retry continued from the kept prefill prefix");

    // Mid-decode cancellation from the sink.
    let model = Arc::new(MockModel::new(Mode::Script(vec![2])));
    let e = engine(&model);
    let prompt = prompt_of(12, 3);
    let cancelled = Arc::new(AtomicBool::new(false));
    let mut pieces = 0;
    let r = {
        let c = cancelled.clone();
        let mut sink = |_: &str| {
            pieces += 1;
            if pieces == 5 {
                c.store(true, Ordering::SeqCst);
            }
            Ok(())
        };
        e.generate(&prompt, &greedy(100), &mut sink, &|| cancelled.load(Ordering::SeqCst)).unwrap()
    };
    assert_eq!(r.finish_reason, FinishReason::Cancelled);
    assert_eq!(r.tokens, vec![2; 5], "stopped after the fifth emitted token");
    assert!(e.cached_length() > prompt.len());

    // Cancelled before starting: the cache is untouched.
    let before = e.cached_tokens();
    let r = e.generate(&prompt_of(8, 8), &greedy(4), &mut |_| Ok(()), &|| true).unwrap();
    assert_eq!((r.finish_reason, r.tokens.len()), (FinishReason::Cancelled, 0));
    assert_eq!(e.cached_tokens(), before);

    // A sink error (the client went away) fails the request and invalidates the cache; the engine serves again.
    let model = Arc::new(MockModel::new(Mode::Script(vec![2])));
    let e = engine(&model);
    let prompt = prompt_of(12, 5);
    let mut calls = 0;
    let mut sink = |_: &str| {
        calls += 1;
        if calls == 2 { Err(std::io::Error::other("client gone")) } else { Ok(()) }
    };
    let err = e.generate(&prompt, &greedy(20), &mut sink, NEVER).unwrap_err();
    assert!(matches!(err, EngineError::Io(_)), "unexpected {err:?}");
    assert_eq!(e.cached_length(), 0, "a failed sink leaves the cache invalid");
    let r = generate(&e, &prompt, 4);
    assert_eq!(r.tokens, vec![2; 4]);
    assert_eq!(r.stats.cached_tokens, 0);
}

/// The paged KV pool and prefix sharing under concurrency: a system prompt is published once, then concurrent slots adopt
/// it (including a fork inside a block), every answer equals its alone oracle, and all blocks come back afterwards.
#[test]
fn paged_kv_pool_shares_prefixes_and_forks_under_concurrency() {
    let mut mm = MockModel::paged(Mode::Hash, 128);
    mm.batch = 96;
    let model = Arc::new(mm);
    let (group, engines, _members) = mixed_group(&model, 4, 16);
    let kv = engines[0].kv_pool().unwrap().clone();
    let pool = Arc::new(
        SlotPool::new(
            engines.clone(),
            Some(admission::Config { max_running: 0, preempt: true, session_max: 0, age_promote: 10_000 * MS }),
            None,
            "kv-e9",
        )
        .unwrap(),
    );
    let system: Vec<i32> = (0..160).map(|i| 2 + ((i * 13 + i / 7) % 24)).collect();
    // Publish the system prompt once (as the first user would).
    let warm = {
        let mut p = system.clone();
        p.extend(prompt_of(30, 100));
        p
    };
    let r = {
        let lease = pool.pick(&warm, None, Priority::Interactive, &|| false, 0).unwrap();
        let r = generate(lease.engine(), &warm, 6);
        drop(lease);
        r
    };
    assert_eq!(r.tokens, greedy_oracle(&warm, 6));
    let after_warm = kv.stats();
    assert_eq!(after_warm.used_blocks, 0, "the mixed lease releases its slot's pin, keeping the blocks cached");
    assert!(after_warm.cached_blocks > 0 && after_warm.cached_blocks <= kv.max_blocks(), "{after_warm:?}");

    // Concurrent users: full shared system + unique tails, and forks inside block 8 (after 133 of 160 shared tokens).
    let mut prompts = Vec::new();
    for i in 0..8 {
        let mut p = system.clone();
        p.extend(prompt_of(24 + (i % 7), 200 + i as i32));
        prompts.push(p);
    }
    for i in 0..4 {
        let mut p = system[..133].to_vec();
        p.extend(prompt_of(20, 300 + i));
        p.push(2 + ((i * 5) % 24));
        p.extend(prompt_of(11, 400 + i));
        prompts.push(p);
    }
    let expected: Vec<Vec<i32>> = prompts.iter().map(|p| greedy_oracle(p, 12)).collect();
    let barrier = Arc::new(Barrier::new(prompts.len()));
    let min_cached = Arc::new(AtomicUsize::new(usize::MAX));
    let errors = Arc::new(Mutex::new(Vec::<String>::new()));
    let mut threads = Vec::new();
    for (i, prompt) in prompts.into_iter().enumerate() {
        let pool = pool.clone();
        let barrier = barrier.clone();
        let min_cached = min_cached.clone();
        let errors = errors.clone();
        let want = expected[i].clone();
        threads.push(std::thread::spawn(move || {
            barrier.wait();
            let lease = match pool.pick(&prompt, None, Priority::Interactive, &|| false, 0) {
                Ok(l) => l,
                Err(e) => {
                    errors.lock().unwrap().push(format!("kv request {i}: {e}"));
                    return;
                }
            };
            let r = lease.engine().generate(&prompt, &greedy(12), &mut |_| Ok(()), NEVER);
            drop(lease);
            match r {
                Ok(r) => {
                    min_cached.fetch_min(r.stats.cached_tokens, Ordering::SeqCst);
                    if r.tokens != want {
                        errors.lock().unwrap().push(format!("kv request {i}: tokens {:?} != oracle {want:?}", r.tokens));
                    }
                }
                Err(e) => errors.lock().unwrap().push(format!("kv request {i}: {e}")),
            }
        }));
    }
    for t in threads {
        t.join().unwrap();
    }
    let errs = errors.lock().unwrap().clone();
    assert!(errs.is_empty(), "KV sharing errors: {errs:?}");
    let min_cached = min_cached.load(Ordering::SeqCst);
    // full shared requests reuse 160 tokens, forks reuse 133 (8 blocks + partial block 8)
    assert!(min_cached >= 128, "every concurrent request adopted the shared blocks (minimum {min_cached})");
    let s = kv.stats();
    assert!(s.used_blocks <= kv.max_blocks(), "the pool stayed within {} blocks", kv.max_blocks());
    assert!(kv.resident_blocks() <= kv.max_blocks());
    assert!(s.copies_on_write > 0, "a fork inside a shared block copied on write: {s:?}");
    assert!(group.mixed_stats()[0] > 0, "mixed passes carried chunks and riders: {:?}", group.mixed_stats());
    let s = kv.stats();
    assert_eq!(s.used_blocks, 0, "no pinned blocks remain");
    assert!(s.cached_blocks > 0 && s.reloads == 0, "the blocks stay cached, none needed a reload: {s:?}");
    assert_eq!(pool.busy(), 0);
    pool.stop();
}

/// Regression: a preemption pause that races a background request finishing on the same slot must not leave a stale
/// pause request that catches the next (idle) request and hangs its first checkpoint.
#[test]
fn preemption_racing_a_finishing_request_never_leaves_a_stale_pause() {
    let model = Arc::new(MockModel::paged(Mode::Script(vec![2]), 128));
    let (group, engines, _members) = mixed_group(&model, 2, 0);
    let pool = Arc::new(
        SlotPool::new(
            engines.clone(),
            Some(admission::Config { max_running: 1, preempt: true, session_max: 0, age_promote: 0 }),
            None,
            "race-e9",
        )
        .unwrap(),
    );
    let (tx, rx) = mpsc::channel::<(&'static str, Vec<i32>)>();
    for round in 0..120u64 {
        let p = pool.clone();
        let t = tx.clone();
        let bg = std::thread::spawn(move || {
            let prompt = prompt_of(14, 10 + (round % 7) as i32);
            let lease = p.pick(&prompt, None, Priority::Background, &|| false, 3_000).expect("background lease");
            let r = lease.engine().generate(&prompt, &greedy(6), &mut |_| Ok(()), NEVER).expect("background generate");
            drop(lease);
            t.send(("bg", r.tokens)).unwrap();
        });
        std::thread::sleep(Duration::from_micros(200 + (round % 5) * 300));
        let p = pool.clone();
        let t = tx.clone();
        let ia = std::thread::spawn(move || {
            let prompt = prompt_of(6, 40);
            let lease = p.pick(&prompt, None, Priority::Interactive, &|| false, 3_000).expect("interactive lease");
            let r = lease.engine().generate(&prompt, &greedy(3), &mut |_| Ok(()), NEVER).expect("interactive generate");
            drop(lease);
            t.send(("ia", r.tokens)).unwrap();
        });
        for what in ["bg", "ia"] {
            let (who, tokens) = rx
                .recv_timeout(Duration::from_secs(5))
                .unwrap_or_else(|_| panic!("round {round}: {what} did not finish (stale pause deadlock?)"));
            assert_eq!(who, what, "round {round}: completion order");
            assert_eq!(tokens.len(), if what == "bg" { 6 } else { 3 }, "round {round}: {what} token count");
        }
        bg.join().unwrap();
        ia.join().unwrap();
        assert_eq!((pool.busy(), pool.admission().unwrap().queued()), (0, 0), "round {round}");
    }
    assert_eq!(pool.admission().unwrap().paused_slots(), 0);
    pool.stop();
    drop(group);
}

/// Prompt-lookup speculation under the mixed scheduler: every slot's drafts are verified in shared passes, answers equal
/// the alone runs, and a draft model proposing the same greedy tokens also agrees.
#[test]
fn speculation_verifies_drafts_in_shared_mixed_passes() {
    let mut mm = MockModel::paged(Mode::Script(vec![2]), 128);
    mm.batch = 32;
    let model = Arc::new(mm);
    let (group, engines, _members) = mixed_group(&model, 4, 1);
    for e in &engines {
        let cfg = SpeculatorConfig::new(SpeculatorMode::Ngram, 6, 3, 1, 4096).unwrap();
        assert!(e.enable_speculation(cfg, None).unwrap(), "speculation enabled on a paged mixed member");
    }
    let prompts: Vec<Vec<i32>> = (0..4)
        .map(|i| {
            let mut p = vec![2i32; 60];
            p.extend(prompt_of(8, i));
            p
        })
        .collect();
    let alone: Vec<Vec<i32>> = (0..4).map(|i| generate(&engines[i], &prompts[i], 40).tokens).collect();
    assert!(alone.iter().all(|t| t == &vec![2; 40]));
    // Drop the alone-run cache so the concurrent run prefills for real (docs 19 mixed speculation check).
    for e in &engines {
        let _ = generate(e, &[5, 6, 7], 1);
        e.release_cache();
    }
    let kv = engines[0].kv_pool().unwrap().clone();
    kv.evict_all_cached();
    let before = group.mixed_stats();
    let barrier = Arc::new(Barrier::new(4));
    let mut threads = Vec::new();
    for i in 0..4 {
        let e = engines[i].clone();
        let p = prompts[i].clone();
        let b = barrier.clone();
        threads.push(std::thread::spawn(move || {
            b.wait();
            e.generate(&p, &greedy(40), &mut |_| Ok(()), NEVER)
        }));
    }
    let mut drafted = 0usize;
    let mut accepted = 0usize;
    for (i, t) in threads.into_iter().enumerate() {
        let r = t.join().unwrap().unwrap();
        assert_eq!(r.tokens, alone[i], "speculative answer of slot {i} equals its alone answer");
        drafted += r.stats.drafted_tokens;
        accepted += r.stats.accepted_tokens;
    }
    let after = group.mixed_stats();
    assert!(drafted > 0, "prompt-lookup speculation drafted tokens");
    assert!(accepted > 0, "some drafts were accepted");
    assert!(after[3] > before[3], "drafts were verified in passes shared with other slots: before {before:?}, after {after:?}");
    assert!(after[0] > before[0], "mixed passes carried verification segments: {:?}", after);
    eprintln!("speculation: drafted {drafted}, accepted {accepted}, verify runs shared {}", after[3] - before[3]);

    // A draft model (its own backend over the same script model) proposes the greedy tokens and agrees.
    let model = Arc::new(MockModel::new(Mode::Script(vec![2])));
    let group = BatchGroup::new();
    group.enable_mixed(MixedConfig { budget: 0, reserve: 0, min_chunk: 16, age_promote: 0, background_cap: 0 });
    let backend = Backend::new(model.clone()).unwrap();
    let member = group.join(backend);
    let e = engine_from_backend(member, 0, None);
    let draft_backend = Backend::new(model.clone()).unwrap();
    let draft = DraftModel::new(draft_backend, VOCAB, None);
    let cfg = SpeculatorConfig::new(SpeculatorMode::Draft, 4, 3, 1, 4096).unwrap();
    assert!(e.enable_speculation_with(cfg, Some(draft), SpeculatorOptions { adaptive_ngram: false, adaptive_draft: false, debug: false }).unwrap());
    let prompt = vec![2i32; 50];
    let r = generate(&e, &prompt, 30);
    assert_eq!(r.tokens, vec![2; 30]);
    assert!(r.stats.drafted_tokens > 0 && r.stats.accepted_tokens > 0, "draft model accepted tokens: {:?}", r.stats);
    e.close();
}
