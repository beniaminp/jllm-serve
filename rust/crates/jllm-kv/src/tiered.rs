//! Port of `kv/TieredSpill.java`: the warm tier of the KV blocks (docs/26): a bounded, least recently used cache of block
//! payloads in host memory in front of a slower [`KvSpill`], usually the SSD block store ([`FileSpill`](crate::FileSpill),
//! possibly through a [`CodecSpill`](crate::CodecSpill) that stores the rows smaller).
//!
//! * [`KvSpill::put`] (a block leaves the hot pool) keeps the payload in host memory. When the tier is over its budget the
//!   least recently used payloads are written to the lower store by the background thread and then dropped from memory;
//!   until the write is done the payload stays readable here, so a block is never in neither tier.
//! * [`KvSpill::get`] serves from memory (fast) or, failing that, from the lower store.
//! * [`KvSpill::prefetch`] (the pool saw a prompt that will adopt this block) reads a block from the lower store into
//!   memory in the background, so that the adoption that follows finds it in host memory.
//!
//! With a budget of 0 it is a plain pass-through. Thread safe.
//!
//! # Rust structure
//!
//! * One I/O thread (`jllm-kv-tier`) fed by a channel replaces Java's single-thread executor. Tasks are boxed closures; if
//!   the thread is gone (after `close`) a demotion runs on the caller's thread and a prefetch is dropped, as Java does when
//!   the executor rejects.
//! * Java's access-ordered `LinkedHashMap` is a small LRU: a hash map plus a `BTreeMap` from a use counter to the key. `get`
//!   and `put` refresh an entry, `has` / `contains` do not, and `collect` walks oldest first, exactly as the Java iterator.
//! * An entry is identified by a unique id instead of object identity: the demotion task removes "its" entry only if the
//!   map still holds the same one.
//! * `drain` waits on a condition variable with the same 100 ms re-check as Java's `wait(100)`.
//!
//! Lock order: the pool's lock, then this tier's lock; the I/O thread takes only this tier's lock and the lower store's, never
//! the pool's.
#![forbid(unsafe_code)]

use crate::spill::{KvSpill, TieredStats};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

struct Entry {
    id: u64,
    tokens: Arc<[i32]>,
    data: Arc<[u8]>,
    demoting: bool,
}

/// Access-ordered map: `touch` moves a key to the young end.
struct Lru {
    map: HashMap<u64, (Entry, u64)>,
    order: BTreeMap<u64, u64>,
    seq: u64,
}

impl Lru {
    fn new() -> Self {
        Lru { map: HashMap::new(), order: BTreeMap::new(), seq: 0 }
    }

    fn contains(&self, k: u64) -> bool {
        self.map.contains_key(&k)
    }

    /// `LinkedHashMap.get` with access order: the entry becomes the youngest.
    fn get(&mut self, k: u64) -> Option<&Entry> {
        let (_, s) = self.map.get_mut(&k)?;
        self.order.remove(s);
        self.seq += 1;
        *s = self.seq;
        self.order.insert(self.seq, k);
        self.map.get(&k).map(|(e, _)| e)
    }

    fn peek(&self, k: u64) -> Option<&Entry> {
        self.map.get(&k).map(|(e, _)| e)
    }

    fn peek_mut(&mut self, k: u64) -> Option<&mut Entry> {
        self.map.get_mut(&k).map(|(e, _)| e)
    }

    /// `put`: inserting or replacing makes the entry the youngest; returns the replaced one.
    fn put(&mut self, k: u64, e: Entry) -> Option<Entry> {
        let old = self.remove(k);
        self.seq += 1;
        self.order.insert(self.seq, k);
        self.map.insert(k, (e, self.seq));
        old
    }

    fn remove(&mut self, k: u64) -> Option<Entry> {
        let (e, s) = self.map.remove(&k)?;
        self.order.remove(&s);
        Some(e)
    }

    fn len(&self) -> usize {
        self.map.len()
    }

    /// Keys oldest first.
    fn keys_oldest_first(&self) -> Vec<u64> {
        self.order.values().copied().collect()
    }
}

struct Inner {
    ram: Lru,
    ram_bytes: u64,
    prefetching: HashSet<u64>,
    prefetched: HashSet<u64>,
    pending: usize,
    next_id: u64,
}

struct Shared {
    lower: Option<Arc<dyn KvSpill>>,
    budget: u64,
    inner: Mutex<Inner>,
    idle: Condvar,
    ram_hits: AtomicU64,
    lower_hits: AtomicU64,
    demotions: AtomicU64,
    prefetches: AtomicU64,
    prefetch_hits: AtomicU64,
    dropped: AtomicU64,
}

type Task = Box<dyn FnOnce() + Send>;

/// The warm tier. See the module comment.
pub struct TieredSpill {
    sh: Arc<Shared>,
    tx: Mutex<Option<Sender<Task>>>,
    io: Mutex<Option<JoinHandle<()>>>,
}

/// A payload picked for demotion (under the lock) and written later.
struct Overflow {
    hash: u64,
    id: u64,
    tokens: Arc<[i32]>,
    data: Arc<[u8]>,
}

impl Shared {
    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Picks the least recently used payloads to push down until the rest fits the budget (under the lock).
    fn collect(&self, g: &mut Inner, out: &mut Vec<Overflow>) {
        let mut over = g.ram_bytes;
        for k in g.ram.keys_oldest_first() {
            if g.ram.peek(k).is_some_and(|x| x.demoting) {
                over -= g.ram.peek(k).unwrap().data.len() as u64;
            }
        }
        for k in g.ram.keys_oldest_first() {
            if over <= self.budget {
                break;
            }
            let x = g.ram.peek_mut(k).unwrap();
            if x.demoting {
                continue;
            }
            x.demoting = true;
            over -= x.data.len() as u64;
            out.push(Overflow { hash: k, id: x.id, tokens: x.tokens.clone(), data: x.data.clone() });
        }
    }
}

impl TieredSpill {
    /// `lower` is where payloads go when this tier is full (`None`: they are dropped); `budget` is the bytes of host memory
    /// this tier may hold (0: nothing is kept here).
    pub fn new(lower: Option<Arc<dyn KvSpill>>, budget: u64) -> TieredSpill {
        let sh = Arc::new(Shared {
            lower,
            budget,
            inner: Mutex::new(Inner {
                ram: Lru::new(),
                ram_bytes: 0,
                prefetching: HashSet::new(),
                prefetched: HashSet::new(),
                pending: 0,
                next_id: 0,
            }),
            idle: Condvar::new(),
            ram_hits: AtomicU64::new(0),
            lower_hits: AtomicU64::new(0),
            demotions: AtomicU64::new(0),
            prefetches: AtomicU64::new(0),
            prefetch_hits: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
        });
        let (tx, rx) = mpsc::channel::<Task>();
        let io = std::thread::Builder::new()
            .name("jllm-kv-tier".into())
            .spawn(move || {
                while let Ok(task) = rx.recv() {
                    task();
                }
            })
            .expect("spawn the KV tier thread");
        TieredSpill { sh, tx: Mutex::new(Some(tx)), io: Mutex::new(Some(io)) }
    }

    pub fn budget(&self) -> u64 {
        self.sh.budget
    }

    /// Runs `task` on the I/O thread; `Err(task)` when the thread has been shut down.
    fn execute(&self, task: Task) -> Result<(), Task> {
        let g = self.tx.lock().unwrap_or_else(|e| e.into_inner());
        match g.as_ref() {
            Some(tx) => tx.send(task).map_err(|e| e.0),
            None => Err(task),
        }
    }

    fn demote(&self, list: Vec<Overflow>) {
        for o in list {
            let sh = self.sh.clone();
            let task: Task = Box::new(move || {
                let ok = sh.lower.as_ref().is_some_and(|l| l.put(o.hash, &o.tokens, &o.data));
                if ok {
                    sh.demotions.fetch_add(1, Ordering::Relaxed);
                } else {
                    sh.dropped.fetch_add(1, Ordering::Relaxed);
                }
                let mut g = sh.lock();
                if g.ram.peek(o.hash).is_some_and(|e| e.id == o.id) {
                    g.ram.remove(o.hash);
                    g.ram_bytes -= o.data.len() as u64;
                }
                g.pending -= 1;
                sh.idle.notify_all();
            });
            self.sh.lock().pending += 1;
            if let Err(task) = self.execute(task) {
                task(); // the I/O thread is shut down: write on the caller's thread
            }
        }
    }

    pub fn stats(&self) -> TieredStats {
        let g = self.sh.lock();
        TieredStats {
            ram_blocks: g.ram.len(),
            ram_bytes: g.ram_bytes,
            ram_budget: self.sh.budget,
            ram_hits: self.sh.ram_hits.load(Ordering::Relaxed),
            lower_hits: self.sh.lower_hits.load(Ordering::Relaxed),
            demotions: self.sh.demotions.load(Ordering::Relaxed),
            prefetches: self.sh.prefetches.load(Ordering::Relaxed),
            prefetch_hits: self.sh.prefetch_hits.load(Ordering::Relaxed),
            dropped: self.sh.dropped.load(Ordering::Relaxed),
        }
    }

    /// Waits until the background writes and prefetches queued so far are done (tests, shutdown).
    pub fn drain(&self) {
        let mut g = self.sh.lock();
        while g.pending > 0 {
            g = match self.sh.idle.wait_timeout(g, Duration::from_millis(100)) {
                Ok((g, _)) => g,
                Err(p) => p.into_inner().0,
            };
        }
    }
}

impl KvSpill for TieredSpill {
    fn has(&self, path_hash: u64) -> bool {
        self.sh.lock().ram.contains(path_hash) || self.sh.lower.as_ref().is_some_and(|l| l.has(path_hash))
    }

    fn put(&self, path_hash: u64, tokens: &[i32], payload: &[u8]) -> bool {
        let n = payload.len() as u64;
        if self.sh.budget == 0 || n > self.sh.budget {
            return self.sh.lower.as_ref().is_some_and(|l| l.put(path_hash, tokens, payload));
        }
        let mut overflow = Vec::new();
        {
            let mut g = self.sh.lock();
            g.next_id += 1;
            let e = Entry { id: g.next_id, tokens: tokens.into(), data: payload.into(), demoting: false };
            let old = g.ram.put(path_hash, e);
            g.ram_bytes = g.ram_bytes + n - old.map_or(0, |o| o.data.len() as u64);
            g.prefetched.remove(&path_hash);
            self.sh.collect(&mut g, &mut overflow);
        }
        self.demote(overflow);
        true
    }

    fn get(&self, path_hash: u64, tokens: &[i32], payload: &mut [u8]) -> bool {
        {
            let mut g = self.sh.lock();
            if let Some(e) = g.ram.get(path_hash)
                && *e.tokens == *tokens && e.data.len() == payload.len() {
                    payload.copy_from_slice(&e.data);
                    self.sh.ram_hits.fetch_add(1, Ordering::Relaxed);
                    if g.prefetched.remove(&path_hash) {
                        self.sh.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                    }
                    return true;
                }
        }
        if let Some(l) = &self.sh.lower
            && l.get(path_hash, tokens, payload) {
                self.sh.lower_hits.fetch_add(1, Ordering::Relaxed);
                return true;
            }
        false
    }

    fn prefetch(&self, path_hash: u64, tokens: &[i32], payload_bytes: usize) {
        let Some(lower) = self.sh.lower.clone() else { return };
        if self.sh.budget == 0 || payload_bytes as u64 > self.sh.budget {
            return;
        }
        {
            let mut g = self.sh.lock();
            if g.ram.contains(path_hash) || !g.prefetching.insert(path_hash) {
                return;
            }
            g.pending += 1;
        }
        let tk: Arc<[i32]> = tokens.into();
        let sh = self.sh.clone();
        let task: Task = Box::new(move || {
            let mut overflow = Vec::new();
            'work: {
                if !lower.has(path_hash) {
                    break 'work;
                }
                let mut buf = vec![0u8; payload_bytes];
                if !lower.get(path_hash, &tk, &mut buf) {
                    break 'work;
                }
                let mut g = sh.lock();
                if !g.ram.contains(path_hash) {
                    g.next_id += 1;
                    let e = Entry { id: g.next_id, tokens: tk.clone(), data: buf.into(), demoting: false };
                    g.ram.put(path_hash, e);
                    g.ram_bytes += payload_bytes as u64;
                    g.prefetched.insert(path_hash);
                    sh.prefetches.fetch_add(1, Ordering::Relaxed);
                    sh.collect(&mut g, &mut overflow);
                }
            }
            // the overflow is written from this (the I/O) thread directly: queueing it behind itself would only reorder
            for o in overflow {
                sh.lock().pending += 1;
                let ok = sh.lower.as_ref().is_some_and(|l| l.put(o.hash, &o.tokens, &o.data));
                if ok {
                    sh.demotions.fetch_add(1, Ordering::Relaxed);
                } else {
                    sh.dropped.fetch_add(1, Ordering::Relaxed);
                }
                let mut g = sh.lock();
                if g.ram.peek(o.hash).is_some_and(|e| e.id == o.id) {
                    g.ram.remove(o.hash);
                    g.ram_bytes -= o.data.len() as u64;
                }
                g.pending -= 1;
            }
            let mut g = sh.lock();
            g.prefetching.remove(&path_hash);
            g.pending -= 1;
            sh.idle.notify_all();
        });
        if self.execute(task).is_err() {
            let mut g = self.sh.lock();
            g.prefetching.remove(&path_hash);
            g.pending -= 1;
            self.sh.idle.notify_all();
        }
    }

    fn remove(&self, path_hash: u64) {
        {
            let mut g = self.sh.lock();
            if let Some(e) = g.ram.remove(path_hash) {
                g.ram_bytes -= e.data.len() as u64;
            }
            g.prefetched.remove(&path_hash);
        }
        if let Some(l) = &self.sh.lower {
            l.remove(path_hash);
        }
    }

    fn files(&self) -> usize {
        self.sh.lock().ram.len() + self.sh.lower.as_ref().map_or(0, |l| l.files())
    }

    fn bytes(&self) -> u64 {
        self.sh.lock().ram_bytes + self.sh.lower.as_ref().map_or(0, |l| l.bytes())
    }

    /// Writes everything held in memory to the lower store (a clean shutdown keeps the blocks).
    fn flush(&self) {
        let mut list = Vec::new();
        {
            let mut g = self.sh.lock();
            for k in g.ram.keys_oldest_first() {
                let x = g.ram.peek_mut(k).unwrap();
                if !x.demoting {
                    x.demoting = true;
                    list.push(Overflow { hash: k, id: x.id, tokens: x.tokens.clone(), data: x.data.clone() });
                }
            }
        }
        self.demote(list);
        self.drain();
    }

    fn close(&self) {
        self.flush();
        self.tx.lock().unwrap_or_else(|e| e.into_inner()).take(); // the thread ends when the channel closes
        if let Some(h) = self.io.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = h.join();
        }
    }

    fn tier_stats(&self) -> Option<TieredStats> {
        Some(self.stats())
    }
}

impl Drop for TieredSpill {
    fn drop(&mut self) {
        self.close();
    }
}
