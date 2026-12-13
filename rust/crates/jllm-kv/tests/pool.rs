//! `KvPoolTest.java` (and the model-free parts of `PagedKvChecks.java`) re-expressed: the block pool, the prefix tree, copy
//! on write, eviction and the spill store, on a fake storage whose "rows" are the rolling hash of the tokens up to their
//! position, so every sharing mistake shows as a wrong row. Plus the stress test with threads and the million-position
//! test of docs/24 §24.2.9.

use jllm_kv::testing::{RowStorage, concat, fill, holds, row_values, tokens};
use jllm_kv::{FileSpill, KvError, KvPool, KvSpill, PagedSequence};
use std::sync::{Arc, Mutex};

fn mk(b: usize, capacity: usize, max_blocks: usize) -> (Arc<RowStorage>, Arc<KvPool>) {
    let st = Arc::new(RowStorage::new(b, capacity));
    let p = KvPool::new(st.clone(), max_blocks, "fake").unwrap();
    (st, p)
}

/// Two conversations with a shared long prefix store it once; branches keep their own tails.
#[test]
fn sharing() {
    let (st, pool) = mk(16, 4000, 1000);
    let sys = tokens(1, 4000);
    let mut a = pool.new_sequence(8192);
    let ta = concat(&sys, sys.len(), &tokens(2, 100));
    fill(&st, &mut a, &ta, 0, ta.len()).unwrap();
    a.publish(&ta, ta.len());
    let blocks_a = pool.resident_blocks();
    assert_eq!(blocks_a, 4100usize.div_ceil(16));
    let mut b = pool.new_sequence(8192);
    let tb = concat(&sys, sys.len(), &tokens(3, 100));
    let m = b.match_prefix(&tb, tb.len() - 1);
    assert!(m >= 4000, "shared prefix found: {m}");
    let got = b.adopt(&tb, m);
    assert!(got == m && holds(&st, &b, &tb, got));
    fill(&st, &mut b, &tb, got, tb.len()).unwrap();
    b.publish(&tb, tb.len());
    let blocks_ab = pool.resident_blocks();
    assert!(blocks_ab < 2 * blocks_a - 240, "{blocks_ab} blocks, flat would be {}", 2 * blocks_a);
    assert!(holds(&st, &a, &ta, ta.len()) && holds(&st, &b, &tb, tb.len()));
    let mut c = pool.new_sequence(8192);
    let tc = concat(&sys, sys.len(), &tokens(4, 50));
    let m3 = c.match_prefix(&tc, tc.len() - 1);
    let got3 = c.adopt(&tc, m3);
    fill(&st, &mut c, &tc, got3, tc.len()).unwrap();
    c.publish(&tc, tc.len());
    assert!(pool.resident_blocks() <= blocks_ab + 5);
    // identical prompt computed twice independently: publishing the second switches it to the first's blocks
    let (st2, p2) = mk(16, 4000, 100);
    let t = tokens(5, 160);
    let (mut x, mut y) = (p2.new_sequence(512), p2.new_sequence(512));
    fill(&st2, &mut x, &t, 0, 160).unwrap();
    fill(&st2, &mut y, &t, 0, 160).unwrap();
    x.publish(&t, 160);
    let before = p2.resident_blocks();
    y.publish(&t, 160);
    assert!(p2.resident_blocks() == before - 10 && p2.stats().dedups == 10);
    assert!(holds(&st2, &y, &t, 160));
}

/// Writing into a shared or published block copies it first; a fork in the middle of a block copies the part it shares.
#[test]
fn copy_on_write() {
    let (st, pool) = mk(16, 4000, 200);
    let t = tokens(10, 200);
    let mut a = pool.new_sequence(1024);
    fill(&st, &mut a, &t, 0, 200).unwrap();
    a.publish(&t, 200);
    let t2 = concat(&t, 40, &tokens(11, 100));
    let mut b = pool.new_sequence(1024);
    let m = b.match_prefix(&t2, t2.len() - 1);
    assert_eq!(m, 40, "a fork at 40 shares 40 tokens");
    let got = b.adopt(&t2, m);
    assert!(got == 40 && holds(&st, &b, &t2, 40));
    fill(&st, &mut b, &t2, 40, t2.len()).unwrap();
    assert!(holds(&st, &a, &t, 200), "the original is untouched by the fork");
    assert!(holds(&st, &b, &t2, t2.len()));
    // the owner rewinds into a published block: it copies, the tree keeps the old rows
    let mut c = pool.new_sequence(1024);
    let m = c.match_prefix(&t, 199);
    let g = c.adopt(&t, m);
    assert!(g >= 192);
    let t3 = concat(&t, 70, &tokens(12, 30));
    fill(&st, &mut a, &t3, 70, 100).unwrap();
    assert!(holds(&st, &c, &t, g), "an adopter does not see a rewrite of another");
    assert!(holds(&st, &a, &t3, 100));
    let before = pool.stats().used_blocks;
    a.truncate(16);
    assert!(pool.stats().used_blocks < before, "truncate releases blocks");
    // a snapshot keeps rows alive while the sequence changes
    let mut d = pool.new_sequence(1024);
    let t4 = tokens(13, 50);
    fill(&st, &mut d, &t4, 0, 50).unwrap();
    let snap = d.snapshot(50).unwrap();
    let t5 = concat(&t4, 20, &tokens(14, 20));
    fill(&st, &mut d, &t5, 20, 40).unwrap();
    let v = row_values(&t4);
    assert!((0..50).all(|p| st.row(snap.block(p / 16), p % 16) == v[p]), "a snapshot still holds the rows");
    drop(snap);
    // sharing a partial last block between sequences copies it on the first write
    let mut e = pool.new_sequence(1024);
    e.share_from(&d, 40).unwrap();
    let copies = st.copies();
    let t6 = concat(&t5, 40, &tokens(15, 5));
    fill(&st, &mut e, &t6, 40, 45).unwrap();
    assert!(st.copies() == copies + 1 && holds(&st, &d, &t5, 40) && holds(&st, &e, &t6, 45));
}

/// LRU eviction of unreferenced blocks, leaf first; a full pool of referenced blocks is an error; the reclaimer.
#[test]
fn eviction() {
    let (st, pool) = mk(16, 4000, 40);
    let sys = tokens(20, 160);
    let mut a = pool.new_sequence(1024);
    fill(&st, &mut a, &sys, 0, 160).unwrap();
    a.publish(&sys, 160);
    a.clear();
    assert!(pool.stats().cached_blocks == 10 && pool.stats().used_blocks == 0);
    let b = pool.new_sequence(1024);
    assert!(b.match_prefix(&sys, 159) >= 144);
    let others: Vec<Vec<i32>> = (0..6).map(|i| tokens(30 + i, 160)).collect();
    for o in &others {
        let mut s = pool.new_sequence(1024);
        fill(&st, &mut s, o, 0, 160).unwrap();
        s.publish(o, 160);
        s.clear();
    }
    let stt = pool.stats();
    assert!(stt.resident_blocks <= 40 && stt.evictions > 0);
    assert!(b.match_prefix(&sys, 159) < 144, "the oldest conversation was evicted");
    assert!(b.match_prefix(&others[5], 159) >= 144, "the newest is still cached");
    // all blocks referenced: exhaustion is an error, not a hang
    let mut hold: Vec<PagedSequence> = Vec::new();
    let mut thrown = false;
    for i in 0..4 {
        let mut s = pool.new_sequence(1024);
        let r = fill(&st, &mut s, &tokens(50 + i, 200), 0, 200);
        hold.push(s);
        if matches!(r, Err(KvError::Exhausted(_))) {
            thrown = true;
            break;
        }
    }
    assert!(thrown, "a pool whose blocks are all referenced says so");
    hold.clear();
    assert_eq!(pool.stats().used_blocks, 0, "everything is released afterwards");
    // an idle holder is asked for its blocks before the pool gives up
    let (st2, p2) = mk(16, 4000, 20);
    let idle = Arc::new(Mutex::new(p2.new_sequence(1024)));
    fill(&st2, &mut idle.lock().unwrap(), &tokens(60, 240), 0, 240).unwrap();
    let mut busy = p2.new_sequence(1024);
    let starved = fill(&st2, &mut busy, &tokens(61, 160), 0, 160).is_err();
    busy.clear();
    let i2 = idle.clone();
    p2.set_reclaimer(Some(Arc::new(move |g| {
        let Ok(mut s) = i2.try_lock() else { return false };
        let any = s.blocks() > 0;
        g.clear(&mut s);
        any
    })));
    fill(&st2, &mut busy, &tokens(61, 160), 0, 160).unwrap();
    assert!(starved && busy.length() == 160 && idle.lock().unwrap().blocks() == 0);
    p2.set_reclaimer(None);
}

/// Evicted blocks go to the spill store and come back, also after a restart (a new pool on the same directory).
#[test]
fn spill() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let (st, pool) = mk(16, 4000, 30);
    let fs = Arc::new(FileSpill::new(d, "fake-model", 1 << 30).unwrap());
    pool.set_spill(Some(fs.clone()));
    let sys = tokens(60, 160);
    let mut a = pool.new_sequence(1024);
    fill(&st, &mut a, &sys, 0, 160).unwrap();
    a.publish(&sys, 160);
    a.clear();
    for i in 0..4 {
        let o = tokens(70 + i, 160);
        let mut s = pool.new_sequence(1024);
        fill(&st, &mut s, &o, 0, 160).unwrap();
        s.publish(&o, 160);
        s.clear();
    }
    assert!(pool.stats().spills > 0 && fs.files() > 0);
    let mut b = pool.new_sequence(1024);
    let mt = b.match_detail(&sys, 159);
    assert!(mt.tokens >= 144 && mt.spilled > 0, "{mt:?}");
    let got = b.adopt(&sys, mt.tokens);
    assert!(got == mt.tokens && holds(&st, &b, &sys, got));
    assert!(pool.stats().reloads > 0);
    b.clear();
    pool.evict_all_cached();
    pool.close();
    // a restart: new pool, same directory
    let (st2, p2) = pool_new(16);
    p2.set_spill(Some(Arc::new(FileSpill::new(d, "fake-model", 1 << 30).unwrap())));
    let mut c = p2.new_sequence(1024);
    let m2 = c.match_prefix(&sys, 159);
    assert!(m2 >= 144);
    let g2 = c.adopt(&sys, m2);
    assert!(g2 == m2 && holds(&st2, &c, &sys, g2));
    // another model's fingerprint sees nothing
    let (_s3, p3) = pool_new(16);
    p3.set_spill(Some(Arc::new(FileSpill::new(d, "other-model", 1 << 30).unwrap())));
    assert_eq!(p3.new_sequence(1024).match_prefix(&sys, 159), 0);
    // a full pool whose evictable blocks are the adopting sequence's own old tail: reading spilled blocks back must free that tail first
    let (st4, p4) = mk(16, 4000, 30);
    p4.set_spill(Some(Arc::new(FileSpill::new(d, "tail-model", 1 << 30).unwrap())));
    let ta = tokens(90, 160);
    let tc = tokens(91, 320);
    let tx = tokens(92, 80);
    let mut sa = p4.new_sequence(1024);
    fill(&st4, &mut sa, &ta, 0, 160).unwrap();
    sa.publish(&ta, 160);
    sa.clear();
    let mut sc = p4.new_sequence(1024);
    fill(&st4, &mut sc, &tc, 0, 320).unwrap();
    sc.publish(&tc, 320);
    let mut sx = p4.new_sequence(1024);
    fill(&st4, &mut sx, &tx, 0, 80).unwrap();
    sx.publish(&tx, 80);
    let mt4 = sc.match_detail(&ta, 159);
    let got4 = sc.adopt(&ta, mt4.tokens);
    assert!(mt4.spilled > 0 && got4 == mt4.tokens && holds(&st4, &sc, &ta, got4), "{mt4:?} {got4}");
    // a budget deletes the oldest files
    let small = FileSpill::new(d, "small", 3 * (16 * 8 + 100)).unwrap();
    let payload = [0u8; 16 * 8];
    for i in 0..10u64 {
        small.put(i, &[0; 16], &payload);
    }
    assert!(small.files() <= 3, "{} files", small.files());
}

fn pool_new(b: usize) -> (Arc<RowStorage>, Arc<KvPool>) {
    mk(b, 4000, 30)
}

/// Several threads on one pool: every sequence reads its own rows afterwards, and the books balance.
#[test]
fn concurrent() {
    let (st, pool) = mk(16, 4000, 2000);
    let sys = Arc::new(tokens(80, 800));
    let handles: Vec<_> = (0..6u64)
        .map(|k| {
            let (st, pool, sys) = (st.clone(), pool.clone(), sys.clone());
            std::thread::spawn(move || {
                let mut good = true;
                for round in 0..30u64 {
                    let t = concat(&sys, sys.len(), &tokens(100 + k * 100 + round, 200 + round as usize));
                    let mut s = pool.new_sequence(2048);
                    let m = s.match_prefix(&t, t.len() - 1);
                    let m = s.adopt(&t, m);
                    fill(&st, &mut s, &t, m, t.len()).unwrap();
                    s.publish(&t, t.len());
                    good &= holds(&st, &s, &t, t.len());
                    s.clear();
                }
                good
            })
        })
        .collect();
    assert!(handles.into_iter().all(|h| h.join().unwrap()), "six threads sharing a prefix read their own rows");
    let s = pool.stats();
    assert!(s.used_blocks == 0 && s.used_blocks + s.cached_blocks == s.resident_blocks);
}

/// The stress test: threads on a small pool that evicts and spills all the time. The debug flags of the block store panic
/// if a block is ever written while read, or the data would be wrong; the books must balance at the end.
#[test]
fn stress_with_eviction_and_spill() {
    let dir = tempfile::tempdir().unwrap();
    let (st, pool) = mk(8, 400, 60);
    pool.set_spill(Some(Arc::new(FileSpill::new(dir.path(), "stress", 1 << 30).unwrap())));
    let sys = Arc::new(tokens(5, 64));
    let handles: Vec<_> = (0..4u64)
        .map(|k| {
            let (st, pool, sys) = (st.clone(), pool.clone(), sys.clone());
            std::thread::spawn(move || {
                for round in 0..60u64 {
                    let t = concat(&sys, if round % 3 == 0 { 40 } else { 64 }, &tokens(k * 1000 + round % 7, 40 + (round as usize % 5) * 8));
                    let mut s = pool.new_sequence(256);
                    let m = s.match_prefix(&t, t.len() - 1);
                    let m = s.adopt(&t, m);
                    assert!(holds(&st, &s, &t, m), "adopted rows are right");
                    match fill(&st, &mut s, &t, m, t.len()) {
                        Ok(()) => {
                            assert!(holds(&st, &s, &t, t.len()));
                            s.publish(&t, t.len());
                            if round % 4 == 0 {
                                s.truncate(20);
                            }
                        }
                        Err(KvError::Exhausted(_)) => {} // 4 slots of ~13 blocks in 60: rare but allowed
                        Err(e) => panic!("{e}"),
                    }
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    let s = pool.stats();
    assert_eq!(s.used_blocks, 0);
    assert_eq!(s.used_blocks + s.cached_blocks, s.resident_blocks);
    assert!(s.evictions > 0 && s.spills > 0, "{s:?}");
}

/// Suspend / resume: the full blocks go through the tree, the tail is kept.
#[test]
fn suspend_resume() {
    let (st, pool) = mk(16, 4000, 40);
    let t = tokens(3, 100);
    let mut s = pool.new_sequence(256);
    fill(&st, &mut s, &t, 0, 100).unwrap();
    let susp = s.suspend(&t, 100).unwrap();
    assert_eq!((s.blocks(), s.length()), (0, 0));
    let got = s.resume(susp, &t);
    assert_eq!(got, 100);
    assert!(holds(&st, &s, &t, 100));
    assert!(matches!(s.suspend(&t, 101), Err(KvError::Invalid(_))));
}

/// docs/24 §24.2.9: a million positions. Block ids, positions and row offsets are `usize` / `u32`, so nothing overflows
/// 2^31 (the flat cache of Java refuses `ctx * kvDim >= 2^31`).
#[test]
fn a_million_positions() {
    let b = 16;
    let n = 1_000_000;
    let blocks = n / b; // 62 500
    let (st, pool) = mk(b, blocks + 10, blocks + 10);
    let t = tokens(42, n);
    let mut s = pool.new_sequence(n);
    let chunk = 8192;
    let v = row_values(&t);
    let mut pos = 0;
    while pos < n {
        let e = (pos + chunk).min(n);
        s.begin_write(pos, e - pos).unwrap();
        for (p, &val) in v.iter().enumerate().take(e).skip(pos) {
            st.set_row(s.block(p / b), p % b, val);
        }
        pos = e;
    }
    assert_eq!((s.length(), s.blocks()), (n, blocks));
    s.publish(&t, n);
    assert_eq!(pool.tree_nodes(), blocks);
    // a second conversation adopts the whole prefix: shared blocks, not copies
    let mut s2 = pool.new_sequence(n);
    let m = s2.match_prefix(&t, n);
    assert_eq!(m, n);
    assert_eq!(s2.adopt(&t, n), n);
    assert_eq!(pool.stats().used_blocks, blocks, "stored once");
    for p in [0, 1, 15, 16, 1_000, 500_000, 999_999] {
        assert_eq!(st.row(s2.block(p / b), p % b), v[p], "position {p}");
    }
    // the path hash of the last block depends on all 62 499 before it
    let mut h = jllm_kv::root_hash();
    for i in 0..blocks {
        h = jllm_kv::path_hash(h, &t[i * b..(i + 1) * b]);
    }
    assert_ne!(h, jllm_kv::root_hash());
    // and a rewrite at the end copies only the last block
    let copies = st.copies();
    s2.begin_write(n - 5, 5).unwrap();
    assert_eq!(st.copies(), copies + 1);
}
