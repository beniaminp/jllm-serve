//! `SchedulerPolicyTest` (planner and admission parts; the suspend part belongs to the KV package) on a deterministic clock,
//! plus the worked examples of docs/25 §25.2.2 and §25.2.3. Threaded cases use the real clock like the Java test.
use jllm_engine::engine::admission::{self, Admission, Ops};
use jllm_engine::engine::clock::ManualClock;
use jllm_engine::engine::planner::{plan, Config, Item, Kind, Pick};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const MS: i64 = 1_000_000;

fn item(r: &'static str, k: Kind, rows: i32, rank: i32, enq: i64) -> Item<&'static str> {
    Item { reference: r, kind: k, rows, rank, enqueued: enq * MS }
}

fn describe(p: &[Pick<&'static str>]) -> String {
    p.iter().map(|p| format!("{}:{}", p.reference, p.rows)).collect::<Vec<_>>().join(" ")
}

#[test]
fn the_planner_builds_the_worked_example_of_docs_25() {
    let cfg = Config::new(288, 16, 0, 0).unwrap();
    let mut pending = vec![item("D1", Kind::Decode, 1, 0, 1), item("P-A", Kind::Chunk, 256, 0, 2), item("V1", Kind::Verify, 5, 0, 3)];
    for i in 2..=6 {
        pending.push(item(["", "", "D2", "D3", "D4", "D5", "D6"][i], Kind::Decode, 1, 0, 3 + i as i64));
    }
    pending.push(item("P-B", Kind::Chunk, 256, 0, 20));
    let picks = plan(&pending, 30 * MS, &cfg);
    assert_eq!(describe(&picks), "P-A:256 D1:1 V1:5 D2:1 D3:1 D4:1 D5:1 D6:1", "one chunk (the older), then every rider by arrival");
    let rows: i32 = picks.iter().map(|p| p.rows).sum();
    assert_eq!(rows, 267);
    // a smaller budget trims the chunk, never the riders
    let picks = plan(&pending, 30 * MS, &Config::new(100, 16, 0, 0).unwrap());
    assert_eq!((picks[0].reference, picks[0].rows), ("P-A", 100 - 11));
    // too little room for a useful piece: the chunk waits, the riders go
    let d = describe(&plan(&pending, 30 * MS, &Config::new(20, 16, 0, 0).unwrap()));
    assert!(d.starts_with("D1:1 V1:5") && !d.contains("P-"), "{d}");
    // interactive chunk before an older background one; aging lifts the background one after the period
    let two = vec![item("bg", Kind::Chunk, 64, 1, 1), item("ia", Kind::Chunk, 64, 0, 5)];
    let aging = Config::new(300, 16, 10 * MS, 0).unwrap();
    assert_eq!(plan(&two, 6 * MS, &aging)[0].reference, "ia");
    assert_eq!(plan(&two, 25 * MS, &aging)[0].reference, "bg", "after 2 aging periods the background chunk counts as interactive and, being older, goes first");
    // the background cap
    let mix = vec![item("bg", Kind::Chunk, 256, 1, 1), item("d", Kind::Decode, 1, 0, 2)];
    let capped = Config::new(288, 16, 0, 64).unwrap();
    assert_eq!(plan(&mix, 3 * MS, &capped)[0].rows, 64);
    assert_eq!(plan(&[item("bg", Kind::Chunk, 256, 1, 1)], 3 * MS, &capped)[0].rows, 256, "alone it is not");
    // never a stall
    let picks = plan(&[item("v", Kind::Verify, 30, 0, 1)], 2 * MS, &Config::new(10, 16, 0, 0).unwrap());
    assert_eq!(picks.len(), 1);
    assert!(plan::<&str>(&[], 0, &capped).is_empty());
    assert!(Config::new(0, 1, 0, 0).is_err());
}

/// Slots are strings; "match" is a table of how much of a prompt (identified by its first token) a slot's cache holds.
#[derive(Clone, Default)]
struct Fake {
    hit: Arc<Mutex<HashMap<String, usize>>>,
    log: Arc<Mutex<Vec<String>>>,
}

impl Ops<String> for Fake {
    fn match_len(&self, slot: &String, prompt: &[i32]) -> usize {
        self.hit.lock().get(&format!("{slot}{}", prompt[0])).copied().unwrap_or(0)
    }
    fn pause(&self, slot: &String) -> bool {
        self.log.lock().push(format!("pause {slot}"));
        true
    }
    fn resume(&self, slot: &String) {
        self.log.lock().push(format!("resume {slot}"));
    }
}

fn names(n: &[&str]) -> Vec<String> {
    n.iter().map(|s| s.to_string()).collect()
}

fn cfg(max_running: usize, preempt: bool, session_max: usize, age_ms: i64) -> admission::Config {
    admission::Config { max_running, preempt, session_max, age_promote: age_ms * MS }
}

fn scripted(slots: &[&str], f: &Fake, c: admission::Config) -> (Admission<String>, Arc<ManualClock>) {
    let clock = Arc::new(ManualClock::new(1_000_000_000));
    (Admission::with_clock(names(slots), Box::new(f.clone()), c, clock.clone()), clock)
}

#[test]
fn cache_aware_routing_and_the_worked_example_of_docs_25() {
    let f = Fake::default();
    let (q, _c) = scripted(&["s0", "s1", "s2"], &f, cfg(0, true, 0, 0));
    f.hit.lock().insert("s17".into(), 5000);
    f.hit.lock().insert("s28".into(), 300);
    let a = q.acquire(&[7], 0, None, &|| false).unwrap();
    assert_eq!(a, "s1", "a prompt goes to the idle slot holding its prefix");
    let b = q.acquire(&[7], 0, None, &|| false).unwrap();
    assert_ne!(b, "s1", "the slot is taken: the same prompt runs elsewhere");
    q.release(&a);
    q.release(&b);

    // docs/25 §25.2.2: two slots busy, three requests wait. R1 class 1 (3000 cached, 4 s), R2 class 0 (0 cached, 0.2 s),
    // R3 class 1 (3000 cached, 0.5 s): the first slot freed goes to R2, the next to R1, then R3.
    let f = Fake::default();
    let (q, clock) = scripted(&["a", "b"], &f, cfg(0, true, 0, 10_000));
    for s in ["a", "b"] {
        for first in [1, 3] {
            f.hit.lock().insert(format!("{s}{first}"), 3000);
        }
    }
    let h1 = q.acquire(&[9], 0, None, &|| false).unwrap();
    let h2 = q.acquire(&[9], 0, None, &|| false).unwrap();
    let r1 = q.enqueue(&[1], 1, None);
    clock.advance_ms(3500);
    let r3 = q.enqueue(&[3], 1, None);
    clock.advance_ms(300);
    let r2 = q.enqueue(&[2], 0, None);
    clock.advance_ms(200);
    assert_eq!(q.queued(), 3);
    q.release(&h1);
    assert!(q.poll(r2).is_some() && q.poll(r1).is_none() && q.poll(r3).is_none(), "class 0 beats class 1 whatever the cache says");
    q.release(&h2);
    assert!(q.poll(r1).is_some() && q.poll(r3).is_none(), "same class as R3, 11000 > 4000: the same hit, R1 waited longer");
    q.release(&"a".to_string());
    q.release(&"b".to_string());
    assert!(q.poll(r3).is_some());
    assert_eq!(q.stats()[0], 2 + 3);

    // had R1 waited 12 s with age-promote 10 s it would be class 0 too and, with the higher score, go first
    let f = Fake::default();
    f.hit.lock().insert("a1".into(), 3000);
    f.hit.lock().insert("b1".into(), 3000);
    let (q, clock) = scripted(&["a", "b"], &f, cfg(0, true, 0, 10_000));
    let h1 = q.acquire(&[9], 0, None, &|| false).unwrap();
    let _h2 = q.acquire(&[9], 0, None, &|| false).unwrap();
    let r1 = q.enqueue(&[1], 1, None);
    clock.advance_ms(11_800);
    let r2 = q.enqueue(&[2], 0, None);
    clock.advance_ms(200);
    q.release(&h1);
    assert!(q.poll(r1).is_some() && q.poll(r2).is_none());
}

#[test]
fn aging_session_limits_and_preemption_on_a_manual_clock() {
    // aging: a background request that waited long enough counts as interactive (and, being older, goes first)
    let f = Fake::default();
    let (q, clock) = scripted(&["x"], &f, cfg(0, true, 0, 150));
    let h = q.acquire(&[9], 0, None, &|| false).unwrap();
    let bg = q.enqueue(&[1], 1, None);
    clock.advance_ms(250);
    let ia = q.enqueue(&[2], 0, None);
    q.release(&h);
    assert!(q.poll(bg).is_some() && q.poll(ia).is_none(), "after 250 ms (aging period 150 ms) the background request goes first");
    // without waiting long enough the interactive one overtakes
    let (q, clock) = scripted(&["x"], &f, cfg(0, true, 0, 150));
    let h = q.acquire(&[9], 0, None, &|| false).unwrap();
    let bg = q.enqueue(&[1], 1, None);
    clock.advance_ms(10);
    let ia = q.enqueue(&[2], 0, None);
    q.release(&h);
    assert!(q.poll(ia).is_some() && q.poll(bg).is_none(), "an interactive request overtakes an older background one");

    // per-session limit
    let (q, _c) = scripted(&["a", "b", "c"], &f, cfg(0, true, 1, 0));
    let s1 = q.acquire(&[1], 0, Some("alice"), &|| false).unwrap();
    let second = q.enqueue(&[2], 0, Some("alice"));
    let other = q.enqueue(&[3], 0, Some("bob"));
    assert!(q.poll(second).is_none() && q.poll(other).is_some(), "a session holding its one slot waits although slots are free; another does not");
    q.release(&s1);
    assert!(q.poll(second).is_some(), "and goes when its first request ends");

    // preemption: one running place, a background request holds it, an interactive one arrives
    let f6 = Fake::default();
    let (q, _c) = scripted(&["a", "b"], &f6, cfg(1, true, 0, 0));
    let bg_slot = q.acquire(&[1], 1, None, &|| false).unwrap();
    let t = q.enqueue(&[2], 0, None);
    let ia = q.poll(t).expect("granted at once by pausing the background slot");
    assert_ne!(ia, bg_slot);
    assert_eq!(*f6.log.lock(), vec![format!("pause {bg_slot}")]);
    assert_eq!((q.paused_slots(), q.running_slots()), (1, 1));
    q.release(&ia);
    assert_eq!(f6.log.lock().last().unwrap(), &format!("resume {bg_slot}"), "when the interactive request ends the paused slot resumes");
    assert_eq!(q.running_slots(), 1);
    assert_eq!(q.stats(), [2, 1, 1, 0]);
    q.release(&bg_slot);
    // an interactive slot is never paused for another interactive request
    let f7 = Fake::default();
    let (q, _c) = scripted(&["a", "b"], &f7, cfg(1, true, 0, 0));
    let run = q.acquire(&[1], 0, None, &|| false).unwrap();
    let w = q.enqueue(&[2], 0, None);
    assert!(q.poll(w).is_none() && f7.log.lock().is_empty());
    q.release(&run);
    assert!(q.poll(w).is_some());
    // preemption off: the interactive request waits
    let f8 = Fake::default();
    let (q, _c) = scripted(&["a", "b"], &f8, cfg(1, false, 0, 0));
    let _bg = q.acquire(&[1], 1, None, &|| false).unwrap();
    let w = q.enqueue(&[2], 0, None);
    assert!(q.poll(w).is_none() && f8.log.lock().is_empty());
    // a request that leaves the queue
    assert_eq!(q.abandon(w), None);
    assert_eq!((q.queued(), q.stats()[3]), (0, 1));
}

/// Regression for the Java livelock (docs/14 §14.11.1): a background slot aged to effective class 0 is not preempted. The
/// unmodified Java loops forever inside `dispatch` (pause, resume, pause, ...) on this very sequence.
#[test]
fn an_aged_background_slot_is_not_preempted_and_nothing_loops() {
    let f = Fake::default();
    let (q, clock) = scripted(&["a", "b"], &f, cfg(1, true, 0, 150));
    let bg = q.acquire(&[1], 1, None, &|| false).unwrap();
    clock.advance_ms(400); // waited 400 ms with a 150 ms period: effective class 0
    let t = q.enqueue(&[2], 0, None);
    assert!(q.poll(t).is_none(), "the aged slot keeps its place");
    assert!(f.log.lock().is_empty(), "no pause, no resume: {:?}", f.log.lock());
    q.release(&bg);
    assert!(q.poll(t).is_some(), "the interactive request goes when the place is free");
}

fn wait_for(c: impl Fn() -> bool, ms: u64) {
    let end = Instant::now() + Duration::from_millis(ms);
    while !c() && Instant::now() < end {
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn waiter(q: &Arc<Admission<String>>, first: i32, rank: i32, session: Option<&'static str>, got: &Arc<Mutex<Option<String>>>, gone: Arc<AtomicBool>) -> std::thread::JoinHandle<()> {
    let (q, got) = (q.clone(), got.clone());
    std::thread::spawn(move || {
        let r = q.acquire(&[first], rank, session, &|| gone.load(Ordering::SeqCst));
        *got.lock() = Some(r.unwrap_or_else(|_| "gone".to_string()));
    })
}

#[test]
fn threaded_queue_with_the_real_clock() {
    let never = || Arc::new(AtomicBool::new(false));
    // the request with the longest cached prefix wins a freed slot
    let f = Fake::default();
    f.hit.lock().insert("x1".into(), 10);
    f.hit.lock().insert("x2".into(), 4000);
    let q = Arc::new(Admission::new(names(&["x"]), Box::new(f.clone()), cfg(0, true, 0, 0)));
    let held = q.acquire(&[9], 0, None, &|| false).unwrap();
    let (g1, g2) = (Arc::new(Mutex::new(None)), Arc::new(Mutex::new(None)));
    let t1 = waiter(&q, 1, 0, None, &g1, never());
    wait_for(|| q.queued() == 1, 2000);
    let t2 = waiter(&q, 2, 0, None, &g2, never());
    wait_for(|| q.queued() == 2, 2000);
    q.release(&held);
    wait_for(|| g1.lock().is_some() || g2.lock().is_some(), 2000);
    assert!(g2.lock().is_some() && g1.lock().is_none(), "of two waiting requests the one with 4000 cached tokens gets the freed slot first");
    q.release(&"x".to_string());
    t1.join().unwrap();
    t2.join().unwrap();
    assert!(g1.lock().is_some(), "the other follows");

    // aging with real time (250 ms against a 150 ms period)
    let f = Fake::default();
    let q = Arc::new(Admission::new(names(&["x"]), Box::new(f), cfg(0, true, 0, 150)));
    let h = q.acquire(&[9], 0, None, &|| false).unwrap();
    let (bg, ia) = (Arc::new(Mutex::new(None)), Arc::new(Mutex::new(None)));
    let tb = waiter(&q, 1, 1, None, &bg, never());
    wait_for(|| q.queued() == 1, 2000);
    std::thread::sleep(Duration::from_millis(250));
    let ti = waiter(&q, 2, 0, None, &ia, never());
    wait_for(|| q.queued() == 2, 2000);
    q.release(&h);
    wait_for(|| bg.lock().is_some() || ia.lock().is_some(), 2000);
    assert!(bg.lock().is_some() && ia.lock().is_none());
    q.release(&"x".to_string());
    tb.join().unwrap();
    ti.join().unwrap();

    // a client that leaves the queue is woken and dropped
    let q = Arc::new(Admission::new(names(&["x"]), Box::new(Fake::default()), cfg(0, true, 0, 0)));
    let h8 = q.acquire(&[9], 0, None, &|| false).unwrap();
    let left = Arc::new(AtomicBool::new(false));
    let r8 = Arc::new(Mutex::new(None));
    let t8 = waiter(&q, 1, 0, None, &r8, left.clone());
    wait_for(|| q.queued() == 1, 2000);
    let t0 = Instant::now();
    left.store(true, Ordering::SeqCst);
    t8.join().unwrap();
    assert!(t0.elapsed() < Duration::from_millis(500), "{:?}", t0.elapsed());
    assert_eq!((r8.lock().clone().as_deref(), q.queued()), (Some("gone"), 0));
    q.release(&h8);
    assert_eq!(q.acquire(&[1], 0, None, &|| false).unwrap(), "x", "its place in line is not held");
}
