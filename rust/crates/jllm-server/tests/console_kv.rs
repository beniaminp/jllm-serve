//! Port of `jllm-web/src/test/java/org/robomiri/jllm/web/models/KvStoreTest.java`: `KvStore` with a real `Engine`
//! over a fake backend whose saved state is its rows (token ids), the tiny committed tokenizer fixture as model
//! tokenizer. Tests skip with a SKIPPED message when the fixture is absent.

use jllm_base::Result as BaseResult;
use jllm_engine::engine::{Engine, Stats};
use jllm_engine::loader::ModelLoader;
use jllm_engine::sampling::SamplingParams;
use jllm_model::backend::{Backend, Model, SlotState, StateReader};
use jllm_model::rope::RopePositions;
use jllm_model::Core;
use jllm_server::console::{KvStore, LoadedModel, WebProperties};
use jllm_tokenizer::chat_template::ChatTemplate;
use jllm_tokenizer::Tokenizer;
use std::any::Any;
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const CTX: usize = 8192;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/server")
}

struct Reader {
    rows: Arc<Mutex<Vec<i32>>>,
}

impl StateReader for Reader {
    fn write(&self, n: usize, out: &mut dyn Write) -> BaseResult<()> {
        let g = self.rows.lock().unwrap();
        for v in &g[..n] {
            out.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }
}

struct FakeSlot {
    rows: Arc<Mutex<Vec<i32>>>,
}

impl SlotState for FakeSlot {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn state_reader(&self) -> Option<Arc<dyn StateReader>> {
        Some(Arc::new(Reader { rows: self.rows.clone() }))
    }
}

struct FakeModel {
    vocab: usize,
    last_load_n: AtomicI32,
    last_load_stored: AtomicI32,
}

impl Model for FakeModel {
    fn name(&self) -> &str {
        "fake-state"
    }
    fn context_length(&self) -> usize {
        CTX
    }
    fn max_batch(&self) -> usize {
        256
    }
    fn new_slot(&self) -> BaseResult<Box<dyn SlotState>> {
        Ok(Box::new(FakeSlot { rows: Arc::new(Mutex::new(vec![0i32; CTX])) }))
    }
    fn set_rope_positions(&self, _slot: &mut dyn SlotState, _from: usize, p: Option<&RopePositions>) -> BaseResult<bool> {
        Ok(p.is_none())
    }
    fn forward(
        &self,
        slot: &mut dyn SlotState,
        tokens: &[u32],
        pos: usize,
        logits: Option<&mut [f32]>,
    ) -> BaseResult<()> {
        let s = slot.as_any_mut().downcast_mut::<FakeSlot>().unwrap();
        let mut rows = s.rows.lock().unwrap();
        let n = tokens.len();
        for (i, &t) in tokens.iter().enumerate() {
            if pos + i < rows.len() {
                rows[pos + i] = t as i32;
            }
        }
        if let Some(out) = logits {
            out.fill(0.0);
            let last = *tokens.last().unwrap_or(&0) as usize;
            let vocab = self.vocab.max(30);
            let idx = 10 + (last.wrapping_mul(31).wrapping_add(pos + n) % (vocab - 20));
            out[idx.min(out.len() - 1)] = 1.0;
        }
        Ok(())
    }
    fn state_format(&self) -> Option<String> {
        Some("fake int32 rows".into())
    }
    fn can_save_while_serving(&self) -> bool {
        true
    }
    fn save_state(&self, slot: &dyn SlotState, n: usize, out: &mut dyn Write) -> BaseResult<()> {
        let s = slot.as_any().downcast_ref::<FakeSlot>().unwrap();
        let rows = s.rows.lock().unwrap();
        for v in &rows[..n] {
            out.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }
    fn load_state_prefix(&self, slot: &mut dyn SlotState, n: usize, stored: usize, input: &mut dyn Read) -> BaseResult<()> {
        self.last_load_n.store(n as i32, Ordering::SeqCst);
        self.last_load_stored.store(stored as i32, Ordering::SeqCst);
        let mut buf = vec![0u8; 4 * n];
        input.read_exact(&mut buf)?;
        let s = slot.as_any_mut().downcast_mut::<FakeSlot>().unwrap();
        let mut rows = s.rows.lock().unwrap();
        for i in 0..n {
            rows[i] = i32::from_le_bytes([buf[4 * i], buf[4 * i + 1], buf[4 * i + 2], buf[4 * i + 3]]);
        }
        jllm_model::backend::skip_state(input, (4 * (stored - n)) as u64)?;
        Ok(())
    }
}

fn tokenizer() -> Option<Arc<Tokenizer>> {
    let p = fixtures().join("tokenizer.json");
    if !p.is_file() {
        eprintln!("SKIPPED: fixture {} not present", p.display());
        return None;
    }
    Some(Arc::new(Tokenizer::load(&p).expect("tiny server tokenizer fixture")))
}

struct Harness {
    dir: tempfile::TempDir,
    store: Arc<KvStore>,
    model: Arc<LoadedModel>,
    backend: Arc<FakeModel>,
    seed: AtomicU32,
}

impl Harness {
    fn new(tok: Arc<Tokenizer>) -> Harness {
        let dir = tempfile::tempdir().unwrap();
        let props = WebProperties {
            kv_cache: true,
            kv_cache_dir: dir.path().join("kv-cache").display().to_string(),
            kv_cache_max_gb: 1.0,
            kv_cache_min_tokens: 512,
            kv_cache_save_after_ms: 0,
            model_dirs: Vec::new(),
            ..WebProperties::defaults()
        };
        let store = Arc::new(KvStore::new(&props));
        let vocab = tok.vocab_size();
        let backend = Arc::new(FakeModel {
            vocab,
            last_load_n: AtomicI32::new(-1),
            last_load_stored: AtomicI32::new(-1),
        });
        let im_end = tok.token_id("<|im_end|>");
        let core = Core {
            architecture: "qwen3".into(),
            model_type: "qwen3".into(),
            dim: 64,
            layers: 1,
            vocab_size: vocab,
            norm_eps: 1e-5,
            tied_embeddings: false,
            bos_token_id: -1,
            eos_token_ids: vec![im_end],
            max_positions: CTX as i32,
            embed_scale: 1.0,
            final_softcap: 0.0,
            norm_plus_one: false,
            description: String::new(),
        };
        let template = ChatTemplate::for_model_type("qwen3").unwrap();
        let engine = Arc::new(
            Engine::builder(Backend::new(backend.clone()).unwrap(), tok, &core, &[im_end])
                .queue_timeout_ms(15_000)
                .template(template)
                .build()
                .unwrap(),
        );
        let model = LoadedModel::from_engines(
            "m".into(),
            "test-source".into(),
            engine,
            Vec::new(),
            BTreeMap::new(),
            0.0,
            Some(store.clone()),
        );
        Harness { dir, store, model, backend, seed: AtomicU32::new(42) }
    }

    fn tokens(&self, n: usize) -> Vec<i32> {
        // deterministic pseudo-random ids (Java's ThreadLocalRandom in the 100..5100 range)
        let mut out = Vec::with_capacity(n);
        let mut s = self.seed.fetch_add(1, Ordering::SeqCst).wrapping_mul(2654435761);
        for _ in 0..n {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            out.push(100 + (s >> 8) as i32 % 5000);
        }
        out
    }

    fn request(&self, prompt: &[i32]) -> Vec<i32> {
        let slot = self.model.pick(prompt).unwrap();
        let greedy = SamplingParams::new(0.0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, 1, 4, vec![]).unwrap();
        let r = slot
            .engine()
            .generate(prompt, &greedy, &mut |_| Ok(()), &|| false)
            .unwrap();
        let _ = &r.stats as &Stats;
        self.model.record_slot(&slot, &r.stats);
        let cached = slot.engine().cached_tokens();
        drop(slot);
        cached
    }

    fn await_files(&self, want: usize) -> jllm_server::console::KvStoreView {
        let end = Instant::now() + Duration::from_secs(20);
        loop {
            let v = self.store.view();
            if v.files == want {
                return v;
            }
            assert!(Instant::now() < end, "expected {want} saved caches, have {} ({:?})", v.files, v.saved);
            thread::sleep(Duration::from_millis(10));
        }
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        self.model.close(2000);
        let _ = self.dir;
    }
}

#[test]
fn saved_conversation_is_skipped_replaced_and_restored() {
    let Some(tok) = tokenizer() else { return };
    let h = Harness::new(tok);
    let a = h.tokens(1200);
    let cached_a = h.request(&a);
    assert!(cached_a.len() >= a.len(), "request cached the prompt and its tokens");
    let v = h.await_files(1);
    assert_eq!(v.saved[0].tokens, cached_a.len(), "the saved cache holds every cached token");
    assert_eq!(v.saved[0].model, "m");
    assert!(v.bytes > 0 && v.saved[0].bytes == v.bytes);
    assert_eq!(v.max_bytes, 1_000_000_000);
    assert_eq!(v.min_tokens, 512);

    // A turn adding less than the minimum growth uses the saved old cache.
    let mut a2 = cached_a.clone();
    a2.extend(h.tokens(100));
    let cached_a2 = h.request(&a2);
    thread::sleep(Duration::from_millis(200));
    let v = h.await_files(1);
    assert_eq!(v.saved[0].tokens, cached_a.len(), "a small growth does not save another file");

    // A larger growth saves again and replaces the file the old prefix is in.
    let mut a3 = cached_a2.clone();
    a3.extend(h.tokens(700));
    let cached_a3 = h.request(&a3);
    let end = Instant::now() + Duration::from_secs(20);
    loop {
        let v = h.store.view();
        if v.files == 1 && v.saved[0].tokens == cached_a3.len() {
            break;
        }
        assert!(Instant::now() < end, "waiting for the replaced cache: {:?}", v.saved);
        thread::sleep(Duration::from_millis(10));
    }

    // Another conversation is a second file.
    let b = h.tokens(900);
    let cached_b = h.request(&b);
    assert!(cached_b.len() >= b.len());
    let v = h.await_files(2);
    assert!(v.saved.iter().any(|s| s.tokens == cached_a3.len()));
    assert!(v.saved.iter().any(|s| s.tokens == cached_b.len()));

    // A prompt starting with 1500 tokens of A restores that prefix from the file.
    let mut c = cached_a3[..1500].to_vec();
    c.extend(h.tokens(300));
    let slot = h.model.pick(&c).unwrap();
    let engine_cached = slot.engine().cached_length();
    assert_eq!(engine_cached, 1500, "the slot restored the longest saved prefix");
    assert_eq!(h.backend.last_load_n.load(Ordering::SeqCst), 1500);
    assert_eq!(h.backend.last_load_stored.load(Ordering::SeqCst), cached_a3.len() as i32);
    let saved = slot.engine().save_cache(&h.dir.path().join("check.kv"), &KvStore::fingerprint(&h.model)).unwrap();
    assert_eq!(saved, 1500, "the restored rows save with the same token count");
    drop(slot);

    // Clearing deletes every saved file.
    let cleared = h.store.clear().unwrap();
    assert!(cleared >= 2, "cleared {cleared} files");
    assert_eq!(h.store.view().files, 0);
    assert!(h.store.view().bytes == 0);
}

#[test]
fn fingerprint_and_hash_are_stable_across_irrelevant_settings() {
    let Some(tok) = tokenizer() else { return };
    let h = Harness::new(tok);
    let fp = KvStore::fingerprint(&h.model);
    assert_eq!(fp, "test-source");
    assert_eq!(KvStore::fingerprint(&h.model), fp);
    let h1 = KvStore::hash(&fp);
    assert_eq!(h1.len(), 24);
    assert_eq!(KvStore::hash(&fp), h1);
    assert_ne!(KvStore::hash("other"), h1);
}

#[test]
fn model_manager_load_from_loader_is_not_needed_for_kv() {
    // ModelLoader::hub is exercised by the console integration test; this guard keeps the import used when the
    // tiny fixture is absent in trimmed checkouts.
    let _ = std::any::type_name::<ModelLoader>();
}
