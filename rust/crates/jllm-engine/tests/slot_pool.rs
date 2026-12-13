//! `SlotPool` (the pool-level assertions of `ServerSlotsTest` that need no HTTP: choosing a slot, prefix copy, the mixed
//! queue with its 503, client-gone drop, preemption through the pause protocol, idle release and the reclaimer).
mod mock;
use jllm_engine::engine::admission;
use jllm_engine::engine::*;
use mock::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

fn prompt_of(n: usize, seed: i32) -> Vec<i32> {
    (0..n as i32).map(|i| 2 + (i * 7 + seed) % 26).collect()
}

fn engines(m: &Arc<MockModel>, n: usize) -> Vec<Arc<Engine>> {
    (0..n).map(|_| Arc::new(engine(m))).collect()
}

fn run(e: &Engine, p: &[i32], n: i32) -> Completion {
    e.generate(p, &greedy(n), &mut |_| Ok(()), NEVER).unwrap()
}

fn pick(pool: &SlotPool, p: &[i32]) -> Lease {
    pool.pick(p, None, Priority::Interactive, &|| false, 0).unwrap()
}

#[test]
fn the_slots_scheduler_continues_conversations_and_picks_the_slot_that_matters_least() {
    let m = Arc::new(MockModel::new(Mode::Hash));
    let es = engines(&m, 3);
    let pool = SlotPool::new(es.clone(), None, None, "test").unwrap();
    assert_eq!((pool.size(), pool.busy()), (3, 0));
    let a = prompt_of(30, 1);
    let l = pick(&pool, &a);
    assert_eq!((l.index(), pool.busy()), (0, 1), "the first empty slot");
    let r = run(l.engine(), &a, 4);
    drop(l);
    assert_eq!(pool.busy(), 0);
    // the next turn of that conversation goes back to slot 0
    let mut a2 = a.clone();
    a2.extend(&r.tokens[..3]);
    a2.push(5);
    let l = pick(&pool, &a2);
    assert_eq!(l.index(), 0);
    assert_eq!(run(l.engine(), &a2, 2).stats.cached_tokens, 33);
    drop(l);
    // an unrelated prompt: slot 0 holds a conversation, so an empty one is taken
    let b = prompt_of(30, 2);
    let lb = pick(&pool, &b);
    assert_eq!(lb.index(), 1);
    run(lb.engine(), &b, 2);
    drop(lb);
    let c = prompt_of(30, 3);
    let lc = pick(&pool, &c);
    assert_eq!(lc.index(), 2);
    run(lc.engine(), &c, 2);
    drop(lc);
    // every slot has a conversation: the least recently used one is taken (slot 0 was used first... then 1, 2)
    let d = prompt_of(30, 4);
    let ld = pick(&pool, &d);
    assert_eq!(ld.index(), 0, "the least recently used");
    // all busy: the request goes to the slot holding the longest prefix of its prompt
    let l1 = pick(&pool, &b);
    assert_eq!(l1.index(), 1);
    let lc2 = pick(&pool, &c);
    assert_eq!(lc2.index(), 2);
    let l_all = pick(&pool, &c);
    assert_eq!(l_all.index(), 2, "all slots are reserved: waits on the one with the longest prefix");
    assert_eq!(pool.busy(), 3);
}

#[test]
fn a_long_shared_prefix_is_copied_into_the_slot_that_matters_least() {
    let m = Arc::new(MockModel::new(Mode::Hash));
    let es = engines(&m, 3);
    let pool = SlotPool::new(es.clone(), None, None, "test").unwrap();
    let long = prompt_of(600, 1);
    for (i, seed) in [(0usize, 5), (1, 6)] {
        let l = pick(&pool, &prompt_of(20, seed));
        assert_eq!(l.index(), i);
        run(l.engine(), &prompt_of(20, seed), 2);
    }
    let l = pick(&pool, &long);
    assert_eq!(l.index(), 2);
    run(l.engine(), &long, 2);
    drop(l); // slot 2 holds 601 positions and was used last
    // a prompt sharing 300 tokens with slot 2's conversation (not a continuation of all of it)
    let mut p = long[..300].to_vec();
    p.extend(prompt_of(10, 9));
    let l = pick(&pool, &p);
    assert_eq!(l.index(), 0, "the least recently used slot, not the donor");
    assert_eq!(m.copies.load(Ordering::SeqCst), 1);
    assert_eq!(l.engine().cached_length(), 300, "the shared prefix was copied");
    assert_eq!(es[2].cached_length(), 601, "the donor keeps its conversation");
    let r = run(l.engine(), &p, 3);
    assert_eq!(r.stats.cached_tokens, 300);
    assert_eq!(r.tokens, greedy_oracle(&p, 3));
}

#[test]
fn the_restorer_sees_the_slot_and_the_prompt() {
    let m = Arc::new(MockModel::new(Mode::Hash));
    let seen = Arc::new(Mutex::new(Vec::<(usize, usize)>::new()));
    let s2 = seen.clone();
    let pool = SlotPool::new(engines(&m, 2), None, Some(Box::new(move |_e, i, p| s2.lock().unwrap().push((i, p.len())))), "t").unwrap();
    drop(pick(&pool, &prompt_of(7, 0)));
    assert_eq!(*seen.lock().unwrap(), vec![(0, 7)]);
    assert!(SlotPool::new(vec![], None, None, "x").is_err());
}

struct Pause {
    log: Mutex<Vec<&'static str>>,
}

impl PauseControl for Pause {
    fn request_pause(&self) -> bool {
        self.log.lock().unwrap().push("request");
        true
    }
    fn await_paused(&self, _ms: u64) -> bool {
        self.log.lock().unwrap().push("await");
        true
    }
    fn resume(&self) {
        self.log.lock().unwrap().push("resume");
    }
}

#[test]
fn the_mixed_queue_503_the_client_that_left_and_preemption() {
    let m = Arc::new(MockModel::new(Mode::Hash));
    let es = engines(&m, 2);
    let cfg = admission::Config { max_running: 1, preempt: true, session_max: 0, age_promote: 0 };
    let pool = Arc::new(SlotPool::new(es.clone(), Some(cfg), None, "mixed-test").unwrap());
    assert!(pool.admission().is_some());
    let pc: Vec<Arc<Pause>> = es.iter().map(|e| {
        let p = Arc::new(Pause { log: Mutex::new(vec![]) });
        e.set_pause_control(Some(p.clone()));
        p
    }).collect();
    // a background request holds the one running place
    let bg = pool.pick(&prompt_of(5, 0), None, Priority::Background, &|| false, 0).unwrap();
    let bg_i = bg.index();
    // an interactive one pauses it and takes the other slot at once
    let ia = pool.pick(&prompt_of(5, 1), None, Priority::Interactive, &|| false, 1000).unwrap();
    assert_ne!(ia.index(), bg_i);
    assert_eq!(*pc[bg_i].log.lock().unwrap(), vec!["request"], "busy() is false for the idle mock engine, so no await");
    assert_eq!(pool.admission().unwrap().paused_slots(), 1);
    // a third request: no slot is idle; it waits the queue timeout and gets the 503 of a busy server
    let t0 = Instant::now();
    let err = pool.pick(&prompt_of(5, 2), None, Priority::Interactive, &|| false, 120).unwrap_err();
    assert!(matches!(&err, EngineError::Overloaded(m) if m == "all 2 slots of mixed-test stayed busy for 120 ms (server.queue-timeout-ms)"), "{err}");
    assert!(t0.elapsed() >= Duration::from_millis(120));
    // a client that leaves while queued
    let t0 = Instant::now();
    let flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (p2, f2) = (pool.clone(), flag.clone());
    let h = std::thread::spawn(move || p2.pick(&prompt_of(5, 3), None, Priority::Interactive, &|| f2.load(Ordering::SeqCst), 0).map(|_| ()));
    while pool.admission().unwrap().queued() == 0 {
        std::thread::sleep(Duration::from_millis(1));
    }
    flag.store(true, Ordering::SeqCst);
    assert!(matches!(h.join().unwrap(), Err(EngineError::Abandoned)));
    assert!(t0.elapsed() < Duration::from_millis(500));
    assert_eq!(pool.admission().unwrap().queued(), 0);
    // finishing the interactive request resumes the paused background one
    let ia_i = ia.index();
    drop(ia);
    assert_eq!(pc[ia_i].log.lock().unwrap().last(), Some(&"resume"), "the lease resumes before releasing");
    assert!(pc[bg_i].log.lock().unwrap().contains(&"resume"), "the paused slot goes on");
    assert_eq!(pool.admission().unwrap().paused_slots(), 0);
    drop(bg);
    pool.stop();
    assert!(pool.stopped());
}

#[test]
fn idle_paged_slots_give_memory_back_by_sweeper_and_under_pressure() {
    let clock = Arc::new(ManualClock::new(10_000_000_000));
    let m = Arc::new(MockModel::paged(Mode::Hash, 8)); // 8 blocks of 16 positions
    let es: Vec<Arc<Engine>> = (0..2).map(|_| Arc::new(engine_with(m.clone(), 0, Some(clock.clone())))).collect();
    let pool = SlotPool::with_clock(es.clone(), None, None, "paged", clock.clone()).unwrap();
    let pool_kv = es[0].kv_pool().unwrap().clone();
    // without housekeeping a second long conversation does not fit next to the first, whose slot pins its blocks
    run(&es[0], &prompt_of(100, 1), 5);
    assert!(run_err(&es[1], &prompt_of(100, 2)), "the pool is exhausted");
    // with it, the pool asks the idle slot to give its blocks back
    pool.enable_paged_housekeeping(0);
    es[1].release_cache(); // what the failed request left
    let r = run(&es[1], &prompt_of(100, 2), 5);
    assert_eq!(r.tokens, greedy_oracle(&prompt_of(100, 2), 5));
    assert_eq!(es[0].cached_length(), 0, "slot 0 was reclaimed");
    // the sweeper releases a slot that has been idle for the configured time (period max(100 ms, idle / 4))
    pool.enable_paged_housekeeping(1);
    clock.advance_ms(5000);
    let t0 = Instant::now();
    while pool_kv.stats().used_blocks > 0 && t0.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(pool_kv.stats().used_blocks, 0, "the idle slot's blocks are back in the pool");
    let freed = Arc::new(AtomicUsize::new(0));
    drop(freed);
    pool.stop(); // joins the sweeper
    assert!(!pool.release_idle(0));
}

fn run_err(e: &Engine, p: &[i32]) -> bool {
    e.generate(p, &greedy(5), &mut |_| Ok(()), NEVER).is_err()
}
