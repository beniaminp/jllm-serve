//! Port of `web/models/KvStore.java`: conversation KV caches on disk (save after an expensive prefill / on unload
//! / before a restore, binary-search prefix restore, LRU eviction, the paged block store).
#![forbid(unsafe_code)]

use super::loaded_model::LoadedModel;
use super::log_buffer;
use super::web_properties::WebProperties;
use indexmap::IndexMap;
use jllm_base::javafmt;
use jllm_engine::engine::cache_file::{self, Header};
use jllm_engine::engine::{Engine, PendingSave, Stats};
use jllm_kv::{FileSpill, KvPool};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::ops::Bound::{Excluded, Included, Unbounded};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Restoring must win at least this many tokens over what the slot already holds.
pub const MIN_GAIN: usize = 256;

struct Entry {
    file: PathBuf,
    tokens: Vec<i32>,
    bytes: u64,
    used: AtomicI64,
}

/// One saved cache, as the console lists it (`SavedView`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedView {
    pub model: String,
    pub tokens: usize,
    pub bytes: u64,
    pub used_at: i64,
}

/// The `/api/kv-cache` answer (`View`); field order enabled, dir, files, bytes, maxBytes, minTokens, saveAfterMs,
/// saved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvStoreView {
    pub enabled: bool,
    pub dir: String,
    pub files: usize,
    pub bytes: u64,
    pub max_bytes: i64,
    pub min_tokens: i32,
    pub save_after_ms: i64,
    pub saved: Vec<SavedView>,
}

struct KvState {
    /// Fingerprint hash -> entries by token list, lexicographic order.
    index: IndexMap<String, BTreeMap<Vec<i32>, Arc<Entry>>>,
    /// Fingerprint hash -> model id, for the console.
    names: BTreeMap<String, String>,
}

/// Why a save happens: what is skipped and whether the caller waits for the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// After a request: skipped when a saved file already covers most of the cache; written in the background.
    AfterRequest,
    /// Before a restore overwrites the slot: written in the background (the restore waits for it).
    BeforeRestore,
    /// Unload / shutdown / the console's button: written before returning.
    Now,
}

pub struct KvStore {
    props: Arc<WebProperties>,
    dir: PathBuf,
    state: Arc<Mutex<KvState>>,
}

fn now_ms() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64)
}

/// `String.format("%.1f")` / `"%.0f"` (half-up rounding, as Java's Formatter).
fn fixed(v: f64, decimals: usize) -> String {
    let scale = 10f64.powi(decimals as i32);
    let rounded = (v * scale + 0.5).floor() / scale;
    format!("{:.*}", decimals, rounded)
}

impl KvStore {
    pub fn new(props: &WebProperties) -> KvStore {
        let dir = std::path::absolute(Path::new(&props.kv_cache_dir)).unwrap_or_else(|_| PathBuf::from(&props.kv_cache_dir));
        KvStore {
            props: Arc::new(props.clone()),
            dir,
            state: Arc::new(Mutex::new(KvState { index: IndexMap::new(), names: BTreeMap::new() })),
        }
    }

    pub fn enabled(&self) -> bool {
        self.props.kv_cache
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// What identifies the keys and values a model computes: its source and the load settings that change them (not
    /// the context size, batch, threads or slots).
    pub fn fingerprint(m: &LoadedModel) -> String {
        let mut sb = m.source().to_string();
        for (k, v) in m.settings() {
            let irrelevant = k == "slots"
                || k == "backend.ctx"
                || k == "backend.batch"
                || k == "backend.threads"
                || k.starts_with("server.")
                || k.starts_with("engine.");
            if !irrelevant {
                sb.push('|');
                sb.push_str(k);
                sb.push('=');
                sb.push_str(v);
            }
        }
        sb
    }

    /// The first 12 bytes of SHA-256, hex lower case (24 chars).
    pub fn hash(fingerprint: &str) -> String {
        let d = Sha256::digest(fingerprint.as_bytes());
        let mut out = String::with_capacity(24);
        for b in &d[..12] {
            out.push_str(&format!("{b:02x}"));
        }
        out
    }

    /// Length of the common prefix of `a` and `b`.
    pub fn common_prefix(a: &[i32], b: &[i32]) -> usize {
        let n = a.len().min(b.len());
        let mut i = 0;
        while i < n && a[i] == b[i] {
            i += 1;
        }
        i
    }

    /// The entry sharing the longest prefix with `tokens`: in lexicographic order it is the entry just before or
    /// just after where `tokens` would be inserted.
    pub fn longest_prefix<'a, V>(map: &'a BTreeMap<Vec<i32>, V>, tokens: &[i32]) -> Option<(&'a Vec<i32>, &'a V)> {
        let lo = map.range::<[i32], _>((Unbounded, Included(tokens))).next_back();
        let hi = map.range::<[i32], _>((Excluded(tokens), Unbounded)).next();
        match (lo, hi) {
            (None, h) => h,
            (l, None) => l,
            (Some(l), Some(h)) => {
                if Self::common_prefix(h.0, tokens) > Self::common_prefix(l.0, tokens) {
                    Some(h)
                } else {
                    Some(l)
                }
            }
        }
    }

    /// The entries of a model's directory, scanning it on first use. Must be called with `state` locked.
    fn entries_locked<'a>(
        props_dir: &Path,
        state: &'a mut KvState,
        h: &str,
        fingerprint: &str,
        model_id: &str,
    ) -> &'a mut BTreeMap<Vec<i32>, Arc<Entry>> {
        state.names.insert(h.to_string(), model_id.to_string());
        if !state.index.contains_key(h) {
            let mut map: BTreeMap<Vec<i32>, Arc<Entry>> = BTreeMap::new();
            let d = props_dir.join(h);
            if d.is_dir() {
                match fs::read_dir(&d) {
                    Ok(rd) => {
                        let mut files: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
                        files.sort();
                        for f in files {
                            let name = f.file_name().and_then(|n| n.to_str()).unwrap_or("");
                            if !name.ends_with(".kv") || !f.is_file() {
                                continue;
                            }
                            match read_entry(&f, fingerprint) {
                                Ok(en) => {
                                    if let Some(dup) = map.insert(en.tokens.clone(), Arc::new(en)) {
                                        let _ = fs::remove_file(&dup.file);
                                    }
                                }
                                Err(msg) => log_buffer::err(format!("kv-cache: ignoring unreadable {}: {msg}", f.display())),
                            }
                        }
                    }
                    Err(e) => log_buffer::err(format!("kv-cache: cannot list {}: {e}", d.display())),
                }
            }
            state.index.insert(h.to_string(), map);
        }
        state.index.get_mut(h).expect("inserted above")
    }

    /// Before a request runs on the slot: loads the prefix of a saved cache that covers the most of `prompt`, when
    /// that beats what the slot holds.
    pub fn restore(&self, m: &Arc<LoadedModel>, engine: &Engine, slot_index: usize, prompt: &[i32]) {
        if !self.enabled() || !engine.can_persist_cache() || prompt.len() <= MIN_GAIN || self.block_sessions(m, engine) {
            return;
        }
        let fp = Self::fingerprint(m);
        let h = Self::hash(&fp);
        let have = engine.cached_prefix(prompt);
        let (best, best_len) = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let map = Self::entries_locked(&self.dir, &mut state, &h, &fp, m.id());
            match Self::longest_prefix(map, prompt) {
                Some((key, en)) => {
                    let len = Self::common_prefix(key, prompt).min(prompt.len().saturating_sub(1));
                    (Some(en.clone()), len)
                }
                None => (None, 0),
            }
        };
        let Some(best) = best else { return };
        if best_len < MIN_GAIN || best_len.saturating_sub(have) < MIN_GAIN {
            return;
        }
        self.save(
            m,
            engine,
            slot_index,
            &format!("before restoring another conversation into slot {slot_index}"),
            Mode::BeforeRestore,
        );
        let t0 = Instant::now();
        match engine.load_cache_prefix(&best.file, &fp, best_len) {
            Ok(n) => {
                best.used.store(now_ms(), Ordering::Release);
                touch(&best.file);
                let name = best.file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                log_buffer::err(format!(
                    "kv-cache: restored {n} of the {} saved tokens of {} into slot {slot_index} from {name} in {} s (the prompt has {})",
                    best.tokens.len(),
                    m.id(),
                    fixed(t0.elapsed().as_secs_f64(), 1),
                    prompt.len()
                ));
            }
            Err(ex) => {
                log_buffer::err(format!(
                    "kv-cache: cannot restore {}: {ex} (deleting it)",
                    best.file.display()
                ));
                self.forget(&h, &best);
            }
        }
    }

    /// After a request, while its slot is still reserved: saves the slot's cache when the prefill was expensive.
    pub fn after_request(&self, m: &Arc<LoadedModel>, engine: &Engine, slot_index: usize, stats: &Stats) {
        if self.enabled()
            && engine.can_persist_cache()
            && stats.prefill_ms >= self.props.kv_cache_save_after_ms as f64
            && !engine.saving()
        {
            let why = format!("after a {} s prefill", fixed(stats.prefill_ms / 1000.0, 1));
            self.save(m, engine, slot_index, &why, Mode::AfterRequest);
        }
    }

    /// Saves every slot of a model (unload, shutdown, or on request), waiting for the files to be written.
    pub fn save_all(&self, m: &Arc<LoadedModel>) {
        if !self.enabled() {
            return;
        }
        for i in 0..m.slot_count() {
            let engine = m.engine_at(i);
            self.save(m, engine, i, "on unload", Mode::Now);
        }
    }

    /// `backend.kv-tier` with a paged pool: conversations are saved as the pool's block files, not one cache file.
    fn block_sessions(&self, m: &LoadedModel, engine: &Engine) -> bool {
        let has_spill = engine
            .with_backend(|b| {
                b.kv_sequence()
                    .and_then(|s| s.as_paged())
                    .map(|p| p.pool().spill().is_some())
                    .unwrap_or(false)
            })
            .unwrap_or(false);
        has_spill && m.settings().get("backend.kv-tier").map(String::as_str) == Some("true")
    }

    fn save_blocks(&self, m: &Arc<LoadedModel>, engine: &Engine, slot_index: usize, why: &str) {
        let tokens = engine.cached_tokens();
        if tokens.len() < self.props.kv_cache_min_tokens as usize {
            return;
        }
        let pool = engine
            .with_backend(|b| b.kv_sequence().and_then(|s| s.as_paged()).map(|p| p.pool().clone()))
            .ok()
            .flatten();
        let Some(pool) = pool else { return };
        let t0 = Instant::now();
        let written = pool.persist(&tokens, tokens.len());
        if written > 0 {
            pool.flush_spill();
            log_buffer::err(format!(
                "kv-cache: saved {} tokens of {} (slot {slot_index}, {why}) as {written} block files in {} s",
                tokens.len(),
                m.id(),
                fixed(t0.elapsed().as_secs_f64(), 2)
            ));
        }
    }

    /// Saves the slot's cache unless it is short or a saved file already holds it.
    pub fn save(&self, m: &Arc<LoadedModel>, engine: &Engine, slot_index: usize, why: &str, mode: Mode) {
        if self.block_sessions(m, engine) {
            self.save_blocks(m, engine, slot_index, why);
            return;
        }
        if !engine.can_persist_cache() {
            return;
        }
        let tokens = engine.cached_tokens();
        if tokens.len() < self.props.kv_cache_min_tokens as usize {
            return;
        }
        let fp = Self::fingerprint(m);
        let h = Self::hash(&fp);
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let map = Self::entries_locked(&self.dir, &mut state, &h, &fp, m.id());
            if let Some((key, entry)) = map.range::<[i32], _>((Included(&tokens[..]), Unbounded)).next()
                && Self::common_prefix(key, &tokens) == tokens.len()
            {
                entry.used.store(now_ms(), Ordering::Release);
                return; // already on disk (the same tokens, or more)
            }
            if mode == Mode::AfterRequest {
                let mut covered = 0usize;
                for en in map.values() {
                    if en.tokens.len() < tokens.len() && Self::common_prefix(&en.tokens, &tokens) == en.tokens.len() {
                        covered = covered.max(en.tokens.len());
                    }
                }
                if tokens.len() - covered < (self.props.kv_cache_min_tokens as usize).max(covered / 4) {
                    return; // most of it is on disk: saved again once it has grown more
                }
            }
        }
        let file = self.dir.join(&h).join(format!("{}-{}-{}.kv", now_ms(), tokens.len(), slot_index));
        let t0 = Instant::now();
        let parent = file.parent().map(Path::to_path_buf).unwrap_or_default();
        if let Err(e) = fs::create_dir_all(&parent) {
            log_buffer::err(format!("kv-cache: cannot save {}: {e}", file.display()));
            return;
        }
        let about = parent.join("model.txt");
        if !about.exists()
            && let Err(e) = fs::write(&about, format!("{}\n{fp}\n", m.id()))
        {
            log_buffer::err(format!("kv-cache: cannot save {}: {e}", file.display()));
            return;
        }
        let pending = match engine.begin_save(&file, &fp) {
            Ok(Some(p)) => p,
            Ok(None) => return,
            Err(ex) => {
                log_buffer::err(format!("kv-cache: cannot save {}: {ex}", file.display()));
                return;
            }
        };
        let begin_ms = t0.elapsed().as_secs_f64() * 1e3;
        let ctx = SaveFinish {
            state: self.state.clone(),
            props: self.props.clone(),
            dir: self.dir.clone(),
            m: m.clone(),
            slot_index,
            why: why.to_string(),
            fp,
            h,
            t0,
            begin_ms,
        };
        match mode {
            Mode::Now => ctx.finish(file, pending),
            Mode::AfterRequest | Mode::BeforeRestore => {
                let _ = thread::Builder::new().name("kv-cache-save".into()).spawn(move || {
                    ctx.finish(file, pending);
                });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_save(
        state: &Mutex<KvState>,
        props: &WebProperties,
        dir: &Path,
        m: &LoadedModel,
        slot_index: usize,
        why: &str,
        file: &Path,
        pending: PendingSave,
        fp: String,
        h: String,
        t0: Instant,
        begin_ms: f64,
    ) {
        let saved = pending.tokens().to_vec();
        if let Err(ex) = pending.write() {
            log_buffer::err(format!("kv-cache: cannot save {}: {ex}", file.display()));
            let _ = fs::remove_file(file);
            return;
        }
        let bytes = fs::metadata(file).map(|x| x.len()).unwrap_or(0);
        log_buffer::err(format!(
            "kv-cache: saved {} tokens of {} (slot {slot_index}, {why}) to {}, {} MB in {} s (the slot was held {} ms)",
            saved.len(),
            m.id(),
            file.display(),
            fixed(bytes as f64 / 1e6, 0),
            fixed(t0.elapsed().as_secs_f64(), 1),
            fixed(begin_ms, 0)
        ));
        let fresh = Arc::new(Entry { file: file.to_path_buf(), tokens: saved.clone(), bytes, used: AtomicI64::new(now_ms()) });
        let mut stale: Vec<Arc<Entry>> = Vec::new();
        {
            let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
            let map = KvStore::entries_locked(dir, &mut st, &h, &fp, m.id());
            let keys: Vec<Vec<i32>> = map.keys().cloned().collect();
            for k in keys {
                if let Some(en) = map.get(&k)
                    && en.tokens.len() < saved.len()
                    && KvStore::common_prefix(&en.tokens, &saved) == en.tokens.len()
                {
                    stale.push(en.clone());
                    map.remove(&k);
                }
            }
            if let Some(dup) = map.insert(saved.clone(), fresh)
                && dup.file != file
            {
                stale.push(dup);
            }
        }
        for en in stale {
            let _ = fs::remove_file(&en.file);
        }
        KvStore::evict_with(state, props);
    }

    fn forget(&self, h: &str, en: &Arc<Entry>) {
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(map) = state.index.get_mut(h)
                && let Some(got) = map.get(&en.tokens)
                && Arc::ptr_eq(got, en)
            {
                map.remove(&en.tokens);
            }
        }
        let _ = fs::remove_file(&en.file);
    }

    fn evict_with(state: &Mutex<KvState>, props: &WebProperties) {
        let max = (props.kv_cache_max_gb * 1e9) as i64;
        let mut delete: Vec<PathBuf> = Vec::new();
        {
            let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
            let mut all: Vec<(String, Arc<Entry>)> = Vec::new();
            for (h, map) in &st.index {
                for en in map.values() {
                    all.push((h.clone(), en.clone()));
                }
            }
            let mut total: u64 = all.iter().map(|x| x.1.bytes).sum();
            all.sort_by_key(|x| x.1.used.load(Ordering::Relaxed));
            for (h, en) in all {
                if (total as i64) <= max {
                    break;
                }
                if let Some(map) = st.index.get_mut(&h) {
                    map.remove(&en.tokens);
                }
                total = total.saturating_sub(en.bytes);
                delete.push(en.file.clone());
            }
        }
        for f in delete {
            if fs::remove_file(&f).is_ok() {
                log_buffer::err(format!(
                    "kv-cache: deleted {} (over the {} GB budget)",
                    f.display(),
                    javafmt::double_to_string(props.kv_cache_max_gb)
                ));
            }
        }
    }

    fn max_bytes(&self) -> i64 {
        (self.props.kv_cache_max_gb * 1e9) as i64
    }

    /// Deletes every saved cache.
    pub fn clear(&self) -> io::Result<usize> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut n = 0usize;
        for map in state.index.values() {
            for en in map.values() {
                if fs::remove_file(&en.file).is_ok() {
                    n += 1;
                }
            }
        }
        for map in state.index.values_mut() {
            map.clear();
        }
        if self.dir.is_dir() {
            let mut files = Vec::new();
            walk_kv(&self.dir, &mut files);
            for f in files {
                if fs::remove_file(&f).is_ok() {
                    n += 1;
                }
            }
        }
        Ok(n)
    }

    pub fn view(&self) -> KvStoreView {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.dir.is_dir() {
            match fs::read_dir(&self.dir) {
                Ok(rd) => {
                    let mut dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
                    dirs.sort();
                    for d in dirs {
                        let h = d.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
                        let about = d.join("model.txt");
                        if !state.index.contains_key(&h)
                            && about.is_file()
                            && let Ok(text) = fs::read_to_string(&about)
                        {
                            let lines: Vec<&str> = text.lines().collect();
                            if lines.len() >= 2 && Self::hash(lines[1]) == h {
                                Self::entries_locked(&self.dir, &mut state, &h, lines[1], lines[0]);
                            }
                        }
                    }
                }
                Err(e) => log_buffer::err(format!("kv-cache: cannot list {}: {e}", self.dir.display())),
            }
        }
        let mut saved = Vec::new();
        let mut bytes = 0u64;
        for (h, map) in &state.index {
            let name = state.names.get(h).cloned().unwrap_or_else(|| h.clone());
            for en in map.values() {
                saved.push(SavedView {
                    model: name.clone(),
                    tokens: en.tokens.len(),
                    bytes: en.bytes,
                    used_at: en.used.load(Ordering::Acquire),
                });
                bytes += en.bytes;
            }
        }
        saved.sort_by_key(|s| std::cmp::Reverse(s.used_at));
        KvStoreView {
            enabled: self.enabled(),
            dir: self.dir.display().to_string(),
            files: saved.len(),
            bytes,
            max_bytes: self.max_bytes(),
            min_tokens: self.props.kv_cache_min_tokens,
            save_after_ms: self.props.kv_cache_save_after_ms,
            saved,
        }
    }

    /// A paged model's evicted blocks go to `<dir>/blocks/<fingerprint>/` (docs/24 §24.3).
    pub fn attach_spill(&self, m: &Arc<LoadedModel>) {
        if !self.props.kv_spill || self.props.kv_spill_max_gb.is_nan() || self.props.kv_spill_max_gb <= 0.0 {
            return;
        }
        let engine = m.engine();
        let pool: Option<Arc<KvPool>> = engine
            .with_backend(|b| b.kv_sequence().and_then(|s| s.as_paged()).map(|p| p.pool().clone()))
            .ok()
            .flatten();
        let Some(pool) = pool else { return };
        if pool.spill().is_some() {
            return;
        }
        let fp = format!("{}|{}", Self::fingerprint(m), pool.format());
        match FileSpill::new(&self.dir.join("blocks"), &fp, (self.props.kv_spill_max_gb * 1e9) as u64) {
            Ok(spill) => pool.set_spill(Some(Arc::new(spill))),
            Err(e) => log_buffer::err(format!("kv-cache: no block store for {}: {e}", m.id())),
        }
    }
}

fn read_entry(f: &Path, fingerprint: &str) -> Result<Entry, String> {
    let hd: Header = cache_file::read_header(f).map_err(|e| e.to_string())?;
    if hd.fingerprint != fingerprint {
        return Err("another model".into());
    }
    let meta = fs::metadata(f).map_err(|e| e.to_string())?;
    let used = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_millis() as i64);
    Ok(Entry { file: f.to_path_buf(), tokens: hd.tokens, bytes: meta.len(), used: AtomicI64::new(used) })
}

fn touch(f: &Path) {
    if let Ok(file) = fs::OpenOptions::new().write(true).open(f) {
        let _ = file.set_modified(SystemTime::now());
    }
}

fn walk_kv(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(rd) = fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                walk_kv(&p, out);
            } else if p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(".kv")) {
                out.push(p);
            }
        }
    }
}

/// Captures the model and the store pieces while a background save thread writes (Java's lambda capturing
/// `LoadedModel m`).
struct SaveFinish {
    state: Arc<Mutex<KvState>>,
    props: Arc<WebProperties>,
    dir: PathBuf,
    m: Arc<LoadedModel>,
    slot_index: usize,
    why: String,
    fp: String,
    h: String,
    t0: Instant,
    begin_ms: f64,
}

impl SaveFinish {
    fn finish(self, file: PathBuf, pending: PendingSave) {
        KvStore::finish_save(
            &self.state,
            &self.props,
            &self.dir,
            &self.m,
            self.slot_index,
            &self.why,
            &file,
            pending,
            self.fp,
            self.h,
            self.t0,
            self.begin_ms,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorted_index_finds_the_longest_prefix() {
        let mut x = 0x1234_5678_9abc_def0u64;
        let mut next = move || {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            (x.wrapping_mul(0x2545F4914F6CDD1D) >> 33) as u32
        };
        for round in 0..200 {
            let mut map: BTreeMap<Vec<i32>, i32> = BTreeMap::new();
            let base: Vec<i32> = (0..40).map(|_| (next() % 3) as i32).collect();
            for k in 0..(1 + next() % 12) {
                let len = (next() as usize % 41) + (next() as usize % 8);
                let mut t = base[..len.min(40)].to_vec();
                t.resize(len, 0);
                for i in (next() as usize % (t.len() + 1))..t.len() {
                    t[i] = (next() % 3) as i32;
                }
                map.insert(t.clone(), k as i32);
            }
            let qlen = (next() as usize % 45).min(44);
            let mut q = base[..qlen.min(40)].to_vec();
            q.resize(qlen, 0);
            for i in (next() as usize % (q.len() + 1))..q.len() {
                q[i] = (next() % 3) as i32;
            }
            let best = map.keys().map(|t| KvStore::common_prefix(t, &q)).max().unwrap_or(0);
            let got = KvStore::longest_prefix(&map, &q).unwrap();
            assert_eq!(best, KvStore::common_prefix(got.0, &q), "round {round}");
        }
    }

    #[test]
    fn fingerprint_skips_load_irrelevant_settings() {
        let dir = tempfile::tempdir().unwrap();
        let props = WebProperties { kv_cache_dir: dir.path().display().to_string(), ..WebProperties::defaults() };
        let store = KvStore::new(&props);
        assert!(store.enabled());
        assert_eq!(KvStore::common_prefix(&[1, 2, 3], &[1, 2, 4]), 2);
        assert_eq!(KvStore::hash("test").len(), 24);
    }
}
