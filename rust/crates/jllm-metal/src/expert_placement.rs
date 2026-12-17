//! Which experts of an MoE model stay in CPU memory when the GPU cannot keep all of them, and the routing counts that
//! choice is made from.
//!
//! Port of `metal/ExpertPlacement.java` (docs/12 expert placement, docs/26 §26.2.6). Routers are far from uniform: in a
//! 128-expert layer a few dozen take most picks, so moving the rarely chosen experts frees as many bytes as whole layers
//! and the CPU computes only the few slots that pick them. Every layer with a CPU expert costs a GPU → CPU → GPU round
//! trip per step, so [`plan`] weighs both with a cost per token (see [`cost`]):
//!
//! ```text
//!     cost = Σ_{layers with a CPU expert} SYNC_US  +  Σ_{CPU experts (l, e)} p(l, e) · expertBytes(l) / CPU_BYTES_PER_US
//! ```
//!
//! `p(l, e)` is the expected number of picks of expert e per token ([`shares`] times topK), from the saved counts plus
//! one. The greedy step takes the move with the lowest cost per byte freed, either the next coldest expert of a layer
//! that already has CPU experts, or a new layer with its k coldest experts. A layer without counts is only ever moved
//! whole. The counts file is `~/.cache/jllm/expert-usage/<hash>-<len>.txt` (see [`stats_file`]); its names use Java's
//! `String.hashCode` so the Java and Rust processes find each other's files.
//!
//! The constants are estimates (Apple Silicon CPU bandwidth, a command-buffer round trip), not measurements; only their
//! ratio matters. They are fields of [`Costs`] so a setting (`backend.metal.cpu-moe.*`) can change them.

use crate::java::{java_len, java_string_hash, lines, split_comma};
use jllm_base::javafmt::trim;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Sender};
use std::sync::{Mutex, OnceLock};

/// Largest count a layer keeps before all its counts are halved (recent use weighs more).
pub const MAX_COUNT: i64 = 1 << 30;

/// The two estimated costs of the planner (Java `ExpertPlacement.SYNC_US` and `CPU_BYTES_PER_US`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Costs {
    /// Cost of one GPU → CPU → GPU round trip, microseconds (`-Djllm.metal.cpuMoeSyncUs`, default 100).
    pub sync_us: f64,
    /// Estimated CPU memory bandwidth, bytes per microsecond (60 GB/s).
    pub cpu_bytes_per_us: f64,
}

impl Default for Costs {
    fn default() -> Costs {
        Costs { sync_us: 100.0, cpu_bytes_per_us: 60e3 }
    }
}

/// Java's `header`: the first line of a counts file, followed by the model key.
pub fn header(model_key: &str) -> String {
    format!("# jllm expert usage: <layer>: picks per expert, summed over runs; {model_key}")
}

/// The share of a layer's picks each expert gets: `(count + 1) / Σ (count + 1)`, uniform without counts (a missing
/// row or one of another length).
pub fn shares(counts: Option<&[i64]>, experts: usize) -> Vec<f64> {
    let c: Vec<i64> = match counts {
        Some(c) if c.len() == experts => c.to_vec(),
        _ => vec![0; experts],
    };
    let mut total = 0.0f64;
    for v in &c {
        total += (v + 1) as f64;
    }
    c.iter().map(|v| (v + 1) as f64 / total).collect()
}

/// The experts to leave on the CPU, `cold[l][e]`; `None` for a dense layer. Nothing moves when `need <= 0`.
///
/// `expert_bytes[l]` is one expert of layer l (gate, up and down; 0 for a dense layer), `experts[l]` its expert count,
/// `top_k[l]` the experts per token, and `counts` the picks per expert (`None`, or a `None` row, for none).
pub fn plan(
    costs: &Costs,
    need: i64,
    expert_bytes: &[i64],
    experts: &[i32],
    top_k: &[i32],
    counts: Option<&[Option<Vec<i64>>]>,
) -> Vec<Option<Vec<bool>>> {
    let layers = expert_bytes.len();
    let mut cold: Vec<Option<Vec<bool>>> = vec![None; layers];
    let mut cost: Vec<Vec<f64>> = vec![Vec::new(); layers]; // per expert, ascending in order[l]
    let mut order: Vec<Vec<usize>> = vec![Vec::new(); layers];
    let mut moved = vec![0usize; layers];
    for l in 0..layers {
        if expert_bytes[l] <= 0 {
            continue;
        }
        let e = experts[l] as usize;
        cold[l] = Some(vec![false; e]);
        let row = counts.and_then(|c| c.get(l)).and_then(|r| r.as_deref());
        let mut p = shares(row, e);
        for x in p.iter_mut() {
            *x *= top_k[l] as f64;
        }
        let mut idx: Vec<usize> = (0..e).collect();
        // ascending by share, then by expert index (the Java comparator)
        idx.sort_by(|&a, &b| p[a].partial_cmp(&p[b]).expect("finite shares").then(a.cmp(&b)));
        cost[l] = idx.iter().map(|&i| p[i] * expert_bytes[l] as f64 / costs.cpu_bytes_per_us).collect();
        order[l] = idx;
    }
    let mut freed: i64 = 0;
    while freed < need {
        let mut best_layer: Option<usize> = None;
        let mut best_k = 0usize;
        let mut best_per_byte = f64::MAX;
        for l in 0..layers {
            if cold[l].is_none() || moved[l] == experts[l] as usize {
                continue;
            }
            if moved[l] > 0 {
                let per_byte = cost[l][moved[l]] / expert_bytes[l] as f64;
                if per_byte < best_per_byte {
                    best_per_byte = per_byte;
                    best_layer = Some(l);
                    best_k = 1;
                }
                continue;
            }
            // opening the layer: the round trip shared by its k coldest experts, k at most what is still needed; a
            // layer without counts only whole
            let known = counts.and_then(|c| c.get(l)).and_then(|r| r.as_ref()).is_some_and(|r| r.len() == experts[l] as usize);
            let max_k = ((need - freed + expert_bytes[l] - 1) / expert_bytes[l]).min(experts[l] as i64);
            let mut sum = costs.sync_us;
            let (k_min, k_max) = if known { (1i64, max_k) } else { (experts[l] as i64, experts[l] as i64) };
            for k in 1..=k_max {
                sum += cost[l][(k - 1) as usize];
                if k < k_min {
                    continue;
                }
                let per_byte = sum / (k as f64 * expert_bytes[l] as f64);
                if per_byte < best_per_byte {
                    best_per_byte = per_byte;
                    best_layer = Some(l);
                    best_k = k as usize;
                }
            }
        }
        let Some(bl) = best_layer else { break }; // everything is on the CPU already
        for _ in 0..best_k {
            let e = order[bl][moved[bl]];
            moved[bl] += 1;
            cold[bl].as_mut().expect("chosen layer has a row")[e] = true;
            freed += expert_bytes[bl];
        }
    }
    cold
}

/// The planner's cost per token, in microseconds, of the placement `cold` under the counts `counts`.
pub fn cost(
    costs: &Costs,
    cold: &[Option<Vec<bool>>],
    expert_bytes: &[i64],
    experts: &[i32],
    top_k: &[i32],
    counts: Option<&[Option<Vec<i64>>]>,
) -> f64 {
    let mut us = 0.0;
    for l in 0..cold.len() {
        let Some(row) = &cold[l] else { continue };
        if expert_bytes[l] <= 0 {
            continue;
        }
        let picks = counts.and_then(|c| c.get(l)).and_then(|r| r.as_deref());
        let p = shares(picks, experts[l] as usize);
        let mut any = false;
        for e in 0..experts[l] as usize {
            if row[e] {
                any = true;
                us += p[e] * top_k[l] as f64 * expert_bytes[l] as f64 / costs.cpu_bytes_per_us;
            }
        }
        if any {
            us += costs.sync_us;
        }
    }
    us
}

/// Every expert of the last `n` MoE layers on the CPU (Java `lastLayers`, the fallback without a planner).
pub fn last_layers(n: i32, expert_bytes: &[i64], experts: &[i32]) -> Vec<Option<Vec<bool>>> {
    let mut cold: Vec<Option<Vec<bool>>> = vec![None; expert_bytes.len()];
    let mut n = n;
    for l in (0..expert_bytes.len()).rev() {
        if expert_bytes[l] > 0 {
            let mut row = vec![false; experts[l] as usize];
            if n > 0 {
                row.iter_mut().for_each(|b| *b = true);
                n -= 1;
            }
            cold[l] = Some(row);
        }
    }
    cold
}

/// `~/.cache/jllm/expert-usage` (Java's `user.home`, here `$HOME`).
pub fn default_stats_dir() -> PathBuf {
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
    home.join(".cache").join("jllm").join("expert-usage")
}

/// `<dir>/<hex String.hashCode>-<hex UTF-16 length>.txt`: the counts file of a model key. The name is only a hash of the
/// key; the file's header holds the key itself (see [`load`]).
pub fn stats_file(dir: &Path, model_key: &str) -> PathBuf {
    let name = format!("{:x}-{:x}.txt", java_string_hash(model_key) as u32, java_len(model_key) as u32);
    dir.join(name)
}

static FILE_LOCK: Mutex<()> = Mutex::new(());

/// The saved counts: one row per layer (`None` for a dense layer or none saved), or `None` without a file, when the
/// file is unreadable, or when it belongs to another model (its header names the model key).
pub fn load(file: &Path, layers: usize, model_key: &str) -> Option<Vec<Option<Vec<i64>>>> {
    let _guard = FILE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    load_locked(file, layers, model_key)
}

fn load_locked(file: &Path, layers: usize, model_key: &str) -> Option<Vec<Option<Vec<i64>>>> {
    if !file.is_file() {
        return None;
    }
    let text = match fs::read_to_string(file) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("warning: ignoring unreadable expert statistics {}: {e}", file.display());
            return None;
        }
    };
    let all = lines(&text);
    if all.is_empty() || all[0] != header(model_key) {
        return None;
    }
    let mut c: Vec<Option<Vec<i64>>> = vec![None; layers];
    for line in &all {
        let Some(colon) = line.find(':') else { continue };
        if line.starts_with('#') {
            continue;
        }
        // a damaged line costs that layer's history, not the file's
        let parsed: Option<(i32, Vec<i64>)> = (|| {
            let l: i32 = trim(&line[..colon]).parse().ok()?;
            let row = split_comma(trim(&line[colon + 1..]))
                .into_iter()
                .map(|v| trim(v).parse::<i64>().ok().map(|x| x.max(0)))
                .collect::<Option<Vec<i64>>>()?;
            Some((l, row))
        })();
        match parsed {
            Some((l, row)) => {
                if l >= 0 && (l as usize) < layers {
                    c[l as usize] = Some(row);
                }
            }
            None => eprintln!("warning: skipping a damaged line of {}", file.display()),
        }
    }
    Some(c)
}

/// [`add`] on the background saver thread, so the decode thread never waits for the file or its lock.
/// One queued save: the file, the model key and the delta of the counts.
type SaveJob = (PathBuf, String, Vec<Option<Vec<i64>>>);

pub fn add_later(file: PathBuf, model_key: String, delta: Vec<Option<Vec<i64>>>) {
    static SAVER: OnceLock<Sender<SaveJob>> = OnceLock::new();
    let tx = SAVER.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<SaveJob>();
        std::thread::Builder::new()
            .name("jllm-expert-stats".into())
            .spawn(move || {
                for (f, k, d) in rx {
                    add(&f, &k, &d);
                }
            })
            .expect("expert statistics saver thread");
        tx
    });
    let _ = tx.send((file, model_key, delta));
}

/// Adds `delta` to the saved counts (halving a layer's that pass [`MAX_COUNT`]) and replaces the file atomically. The
/// in-process lock orders this process's backends; an exclusive file lock orders other processes on the same model.
/// Layers with a `None` delta row are not written, as in Java.
pub fn add(file: &Path, model_key: &str, delta: &[Option<Vec<i64>>]) {
    let _guard = FILE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let Some(parent) = file.parent() else { return };
    if let Err(e) = fs::create_dir_all(parent) {
        eprintln!("warning: could not save expert statistics {}: {e}", file.display());
        return;
    }
    let name = file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let lock_path = file.with_file_name(format!("{name}.lock"));
    let lock = match fs::OpenOptions::new().create(true).write(true).truncate(false).open(&lock_path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("warning: could not save expert statistics {}: {e}", file.display());
            return;
        }
    };
    if let Err(e) = lock.lock() {
        eprintln!("warning: could not save expert statistics {}: {e}", file.display());
        return;
    }
    if let Err(e) = add_locked(file, &name, model_key, delta) {
        eprintln!("warning: could not save expert statistics {}: {e}", file.display());
    }
    // the lock is released when `lock` is dropped
}

fn add_locked(file: &Path, name: &str, model_key: &str, delta: &[Option<Vec<i64>>]) -> std::io::Result<()> {
    let c = load_locked(file, delta.len(), model_key).unwrap_or_else(|| vec![None; delta.len()]);
    let mut out = vec![header(model_key)];
    for (l, d) in delta.iter().enumerate() {
        let Some(d) = d else { continue };
        let mut row: Vec<i64> = match &c[l] {
            Some(r) if r.len() == d.len() => r.clone(),
            _ => vec![0; d.len()],
        };
        let mut sum: i64 = 0;
        for i in 0..row.len() {
            row[i] += d[i];
            sum += row[i];
        }
        if sum > MAX_COUNT {
            for v in row.iter_mut() {
                *v /= 2;
            }
        }
        let body: Vec<String> = row.iter().map(|v| v.to_string()).collect();
        out.push(format!("{l}:{}", body.join(",")));
    }
    let parent = file.parent().unwrap_or(Path::new("."));
    let tmp = parent.join(format!("{name}.{}.{}.tmp", std::process::id(), tmp_stamp()));
    let result = (|| {
        let mut f = fs::File::create(&tmp)?;
        for line in &out {
            f.write_all(line.as_bytes())?;
            f.write_all(b"\n")?;
        }
        f.sync_all()?;
        fs::rename(&tmp, file)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

fn tmp_stamp() -> u128 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) as u128;
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    (t << 16) ^ n
}
