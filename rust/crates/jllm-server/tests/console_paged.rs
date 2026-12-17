//! Port of `jllm-web/src/test/java/org/robomiri/jllm/web/models/PagedSlotsTest.java` (the four slot cases) to the
//! Rust `LoadedModel` / `SlotPool` / `KvPool`: shared prefixes are stored once, idle slots return their blocks,
//! a full pool asks idle slots for their blocks, and with `KvStore.attachSpill` evicted blocks come back from disk.
//! The tiny committed tokenizer fixture stands in for the Qwen3 tokenizer; the fake backend's rows are token ids.

use jllm_base::{json, Result as BaseResult, Value};
use jllm_engine::engine::{Engine, Stats};
use jllm_engine::sampling::SamplingParams;
use jllm_kv::storage::KvStorage;
use jllm_kv::{KvPool, KvSequence, PagedSequence};
use jllm_model::backend::{Backend, Model, SlotState};
use jllm_model::rope::RopePositions;
use jllm_model::Core;
use jllm_server::console::{KvStore, LoadedModel, WebProperties};
use jllm_tokenizer::chat_template::ChatTemplate;
use jllm_tokenizer::Tokenizer;
use std::any::Any;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

const BYTES_PER_TOKEN: u64 = 28 * 2 * 1024 * 2;
const CTX: usize = 8192;
const BLOCK: usize = 16;

struct IntStorage {
    rows: Mutex<Vec<Vec<i32>>>,
}

impl IntStorage {
    fn new(blocks: usize) -> IntStorage {
        IntStorage { rows: Mutex::new(vec![vec![0i32; BLOCK]; blocks]) }
    }
    fn set(&self, block: u32, row: usize, v: i32) {
        self.rows.lock().unwrap()[block as usize][row] = v;
    }
    fn get(&self, block: u32, row: usize) -> i32 {
        self.rows.lock().unwrap()[block as usize][row]
    }
}

impl KvStorage for IntStorage {
    fn block_tokens(&self) -> usize {
        BLOCK
    }
    fn spill_bytes(&self) -> usize {
        4 * BLOCK
    }
    fn resident_bytes(&self) -> u64 {
        BYTES_PER_TOKEN * BLOCK as u64
    }
    fn grow(&self, blocks: usize) {
        let mut r = self.rows.lock().unwrap();
        while r.len() < blocks {
            r.push(vec![0; BLOCK]);
        }
    }
    fn copy(&self, src: u32, dst: u32, _rows: usize) {
        let mut r = self.rows.lock().unwrap();
        let v = r[src as usize].clone();
        r[dst as usize] = v;
    }
    fn save(&self, block: u32, dst: &mut [u8]) {
        let r = self.rows.lock().unwrap();
        for (i, v) in r[block as usize].iter().enumerate() {
            dst[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    fn load(&self, block: u32, src: &[u8]) {
        let mut r = self.rows.lock().unwrap();
        for i in 0..BLOCK {
            r[block as usize][i] = i32::from_le_bytes([src[4 * i], src[4 * i + 1], src[4 * i + 2], src[4 * i + 3]]);
        }
    }
}

struct PagedSlot {
    seq: PagedSequence,
    storage: Arc<IntStorage>,
}

impl SlotState for PagedSlot {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn kv_sequence(&self) -> Option<&dyn KvSequence> {
        Some(&self.seq)
    }
    fn kv_sequence_mut(&mut self) -> Option<&mut dyn KvSequence> {
        Some(&mut self.seq)
    }
}

struct PagedModel {
    pool: Arc<KvPool>,
    storage: Arc<IntStorage>,
    vocab: usize,
}

impl Model for PagedModel {
    fn name(&self) -> &str {
        "paged-fake"
    }
    fn context_length(&self) -> usize {
        CTX
    }
    fn max_batch(&self) -> usize {
        256
    }
    fn new_slot(&self) -> BaseResult<Box<dyn SlotState>> {
        Ok(Box::new(PagedSlot { seq: self.pool.new_sequence(CTX), storage: self.storage.clone() }))
    }
    fn set_rope_positions(&self, _slot: &mut dyn SlotState, _from: usize, p: Option<&RopePositions>) -> BaseResult<bool> {
        Ok(p.is_none())
    }
    fn forward(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits: Option<&mut [f32]>) -> BaseResult<()> {
        let s = slot.as_any_mut().downcast_mut::<PagedSlot>().unwrap();
        s.seq.begin_write(pos, tokens.len()).map_err(jllm_base::Error::other)?;
        for (i, &t) in tokens.iter().enumerate() {
            let p = pos + i;
            let b = s.seq.block(p / BLOCK);
            s.storage.set(b, p % BLOCK, t as i32);
        }
        if let Some(out) = logits {
            out.fill(0.0);
            let vocab = self.vocab.max(30);
            let last = *tokens.last().unwrap_or(&0) as usize;
            let idx = 10 + (last.wrapping_mul(31).wrapping_add(pos) % (vocab - 20));
            out[idx.min(out.len() - 1)] = 1.0;
        }
        Ok(())
    }
}

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/server")
}

fn tokenizer() -> Option<Arc<Tokenizer>> {
    let p = fixtures().join("tokenizer.json");
    if !p.is_file() {
        eprintln!("SKIPPED: fixture {} not present", p.display());
        return None;
    }
    Some(Arc::new(Tokenizer::load(&p).expect("tiny server tokenizer fixture")))
}

struct Setup {
    dir: tempfile::TempDir,
    model: Arc<LoadedModel>,
    pool: Arc<KvPool>,
    store: Arc<KvStore>,
    storage: Arc<IntStorage>,
    e0: Arc<Engine>,
    e1: Arc<Engine>,
}

fn setup(tok: Arc<Tokenizer>, blocks: usize, spill: bool) -> Setup {
    let dir = tempfile::tempdir().unwrap();
    let props = WebProperties {
        log_lines: 100,
        kv_cache: false,
        kv_cache_dir: dir.path().display().to_string(),
        kv_cache_max_gb: 1.0,
        kv_cache_min_tokens: 512,
        kv_cache_save_after_ms: 0,
        model_dirs: Vec::new(),
        kv_spill: spill,
        kv_spill_max_gb: 1.0,
        kv_idle_release_seconds: 120,
        ..WebProperties::defaults()
    };
    let store = Arc::new(KvStore::new(&props));
    let storage = Arc::new(IntStorage::new(blocks));
    let pool = KvPool::new(storage.clone(), blocks, "int rows").expect("pool");
    let vocab = tok.vocab_size();
    let core = Core {
        architecture: "qwen3".into(),
        model_type: "qwen3".into(),
        dim: 64,
        layers: 1,
        vocab_size: vocab,
        norm_eps: 1e-5,
        tied_embeddings: false,
        bos_token_id: -1,
        eos_token_ids: Vec::new(),
        max_positions: CTX as i32,
        embed_scale: 1.0,
        final_softcap: 0.0,
        norm_plus_one: false,
        description: String::new(),
    };
    let template = ChatTemplate::for_model_type("qwen3").unwrap();
    let backend = Arc::new(PagedModel { pool: pool.clone(), storage: storage.clone(), vocab });
    let make_engine = || -> Arc<Engine> {
        Arc::new(
            Engine::builder(Backend::new(backend.clone()).unwrap(), tok.clone(), &core, &[])
                .queue_timeout_ms(15_000)
                .template(template.clone())
                .build()
                .unwrap(),
        )
    };
    let e0 = make_engine();
    let e1 = make_engine();
    let model = LoadedModel::from_engines(
        "m".into(),
        "paged-test".into(),
        e0.clone(),
        vec![e1.clone()],
        BTreeMap::new(),
        0.0,
        Some(store.clone()),
    );
    store.attach_spill(&model);
    Setup { dir, model, pool, store, storage, e0, e1 }
}

impl Drop for Setup {
    fn drop(&mut self) {
        let _ = self.model.close(2000);
        let _ = self.store.clear();
        let _ = &self.dir;
    }
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed)
    }
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn tokens(&mut self, n: usize) -> Vec<i32> {
        (0..n).map(|_| 100 + (self.next() % 5000) as i32).collect()
    }
}

fn concat(a: &[i32], b: &[i32]) -> Vec<i32> {
    let mut c = a.to_vec();
    c.extend_from_slice(b);
    c
}

fn request(model: &Arc<LoadedModel>, prompt: &[i32]) -> (Stats, Arc<Engine>) {
    let slot = model.pick(prompt).unwrap();
    let greedy = SamplingParams::new(0.0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, 1, 4, Vec::new()).unwrap();
    let r = slot.engine().generate(prompt, &greedy, &mut |_| Ok(()), &|| false).unwrap();
    let engine = slot.engine().clone();
    drop(slot);
    (r.stats, engine)
}

fn rows_of(engine: &Engine, storage: &IntStorage, n: usize) -> Vec<i32> {
    engine
        .with_backend(|b| {
            b.with_slot(|slot| {
                let seq = slot.kv_sequence().unwrap().as_paged().unwrap();
                (0..n).map(|p| storage.get(seq.block(p / BLOCK), p % BLOCK)).collect::<Vec<i32>>()
            })
        })
        .unwrap()
}

#[test]
fn two_conversations_with_a_shared_prefix_store_it_once() {
    let Some(tok) = tokenizer() else { return };
    let s = setup(tok, 2000, false);
    let mut r = Rng::new(5);
    let system = r.tokens(4000);
    let a = concat(&system, &r.tokens(120));
    let b = concat(&system, &r.tokens(150));
    let (sa, ea) = request(&s.model, &a);
    let one = s.pool.stats().resident_bytes;
    let (sb, eb) = request(&s.model, &b);
    let both = s.pool.stats().resident_bytes;
    let flat = ((a.len() + 4 + b.len() + 4) as u64) * BYTES_PER_TOKEN;
    assert_eq!(sa.cached_tokens, 0, "the first conversation prefills everything");
    assert!(sb.cached_tokens >= 3984, "the second takes the system prompt from the pool: {}", sb.cached_tokens);
    assert!(both < (one as f64 * 1.1) as u64, "the shared prefix is stored once: {both} vs {one}");
    assert!(both < (flat as f64 * 0.55) as u64, "about half of what two flat caches hold: {both} vs {flat}");
    let rows_a = rows_of(&ea, &s.storage, 4000);
    let rows_b = rows_of(&eb, &s.storage, 4000);
    assert_eq!(rows_a, a[..4000], "the first slot reads its rows");
    assert_eq!(rows_b, b[..4000], "the second reads the shared rows");
    // the first conversation's next turn is still cached whole, in its own slot
    let cached_any = {
        let c0 = s.e0.cached_tokens();
        if c0.len() >= a.len() { c0 } else { s.e1.cached_tokens() }
    };
    let a2 = concat(&cached_any, &r.tokens(30));
    let (s2, _) = request(&s.model, &a2);
    assert!(s2.cached_tokens >= a.len(), "a retry/continuation reuses the whole conversation: {}", s2.cached_tokens);
}

#[test]
fn an_idle_slot_gives_its_blocks_back_and_the_conversation_is_still_found() {
    let Some(tok) = tokenizer() else { return };
    let s = setup(tok, 600, false);
    let mut r = Rng::new(21);
    let a = r.tokens(4100);
    request(&s.model, &a);
    let held = s.pool.stats().used_blocks;
    assert!(held >= 256, "the slot holds its conversation: {held} blocks");
    assert!(!s.model.release_idle(60_000), "not idle for a minute yet");
    assert_eq!(held, s.pool.stats().used_blocks);
    assert!(s.model.release_idle(0), "idle: released");
    let st = s.pool.stats();
    assert_eq!(0, st.used_blocks, "no block is referenced any more");
    assert!(st.cached_blocks >= 256, "the conversation's full blocks stay in the tree: {}", st.cached_blocks);
    let (back, _) = request(&s.model, &concat(&a, &r.tokens(30)));
    assert!(back.cached_tokens >= 4080, "the next turn finds it through the tree: {}", back.cached_tokens);
}

#[test]
fn a_full_pool_asks_idle_slots_for_their_blocks() {
    let Some(tok) = tokenizer() else { return };
    let s = setup(tok, 300, false);
    s.model.enable_paged_housekeeping(0);
    let mut r = Rng::new(23);
    let a = r.tokens(4100);
    let c = r.tokens(4100);
    request(&s.model, &a);
    let (sc, _) = request(&s.model, &c);
    assert_eq!(sc.cached_tokens, 0);
    assert!(s.pool.stats().resident_blocks <= 300, "resident blocks: {}", s.pool.stats().resident_blocks);
}

#[test]
fn an_evicted_conversation_comes_back_from_the_block_store() {
    let Some(tok) = tokenizer() else { return };
    let s = setup(tok, 560, true);
    let mut r = Rng::new(9);
    let a = r.tokens(4100);
    let c = r.tokens(4100);
    let d = r.tokens(4100);
    request(&s.model, &a);
    request(&s.model, &c);
    request(&s.model, &d);
    let st = s.pool.stats();
    assert!(st.evictions > 0 && st.spills > 0, "blocks were evicted and spilled: {} / {}", st.evictions, st.spills);
    assert!(st.resident_blocks <= 560);
    let (back, engine) = request(&s.model, &concat(&a, &r.tokens(20)));
    let st = s.pool.stats();
    eprintln!(
        "evicted conversation: {} of {} tokens came back ({} blocks reloaded from {} files)",
        back.cached_tokens,
        a.len(),
        st.reloads,
        st.spill_files
    );
    assert!(back.cached_tokens >= 3000, "most of the first conversation came back: {}", back.cached_tokens);
    assert!(st.reloads > 0, "from disk");
    // `/api/memory` uses the same backend memoryReport (docs/26): the paged pool describes its tiers.
    let report: Value = engine.with_backend(|b| b.memory_report()).unwrap().unwrap();
    let kv = report.get("kv").unwrap();
    assert_eq!(kv.get("mode").and_then(Value::as_str), Some("paged"));
    assert!(kv.get("hot").is_some() && kv.get("traffic").is_some());
    let _ = json::write(&report);
}
