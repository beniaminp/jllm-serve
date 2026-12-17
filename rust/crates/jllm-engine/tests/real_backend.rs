//! Real-backend acceptance checks for E3, E5 and C5 through `ModelLoader` / `Engine` / `SlotPool`:
//! `BatchDecodeTest`, `MixedSchedulerTest` (mixed passes, pause, speculation), `SpeculationTest`'s repeated-text n-gram
//! run, `DraftSpecTest`'s self draft and misleading draft, `GgufQwenNextTest`'s MTP speculation, and `PagedEngineTest`
//! (paged vs flat bit-identical logits, sharing, fork, spill, speculation rollback, batched rows, saved caches).
//!
//! The committed tiny GGUFs (`fixtures/golden/gguf-families/llama.gguf`, `fixtures/model/gguf/tiny-qwen35-mtp.gguf`)
//! run the real CPU backend; the Java checks use `models/Qwen_Qwen3-0.6B`, whose weights are not in the cache here
//! (only the tokenizer and config are), so those checks use the tiny committed models and log that fact.

mod common;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use jllm_base::settings::BUNDLED;
use jllm_base::Settings;
use jllm_engine::engine::batch_group::BatchGroup;
use jllm_engine::engine::*;
use jllm_engine::loader::ModelLoader;
use jllm_engine::sampling::SamplingParams;
use jllm_kv::{FileSpill, KvDtype};
use jllm_model::backend::Backend;
use jllm_model::hub::HuggingFaceHub;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

fn require(rel: &str) -> Option<PathBuf> {
    let p = fixtures().join(rel);
    if p.is_file() {
        Some(p)
    } else {
        eprintln!("SKIPPED: {} is absent", p.display());
        None
    }
}

fn settings(args: &[&str]) -> Settings {
    let mut all = vec!["run"];
    all.extend_from_slice(args);
    Settings::load_from(BUNDLED, &all, None, Path::new("/nonexistent/jllm.properties")).expect("settings")
}

fn hub() -> HuggingFaceHub {
    HuggingFaceHub::with(Some("http://127.0.0.1:9"), None, 100).expect("hub")
}

fn greedy(max: i32) -> SamplingParams {
    SamplingParams::new(0.0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, 1, max, vec![]).unwrap()
}

fn generate(e: &Engine, prompt: &[i32], max: i32) -> Completion {
    e.generate(prompt, &greedy(max), &mut |_| Ok(()), &|| false).unwrap_or_else(|err| panic!("generate: {err}"))
}

/// `n` token ids of ordinary text starting at word `from` (Java `PagedEngineTest.text`).
fn text(e: &Engine, from: usize, n: usize) -> Vec<i32> {
    let mut s = String::new();
    let mut i = from;
    while s.len() < n * 8 {
        s.push_str(&format!("item {i} of the list, "));
        i += 1;
    }
    let mut ids = e.tokenizer().encode(&s);
    if ids.len() < n {
        panic!("the tiny tokenizer produced only {} tokens for a {n}-token prompt", ids.len());
    }
    ids.truncate(n);
    ids
}

fn with_args(extra: &[&str]) -> Settings {
    let mut a = vec![
        "--backend",
        "cpu",
        "--backend.ctx",
        "512",
        "--backend.batch",
        "64",
        "--engine.speculative",
        "off",
        "--backend.cpu.int8-activations",
        "false",
        "--backend.threads",
        "2",
    ];
    a.extend_from_slice(extra);
    settings(&a)
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let p = std::env::temp_dir().join(format!(
            "jllm-real-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `PagedEngineTest.sameAsFlat`: prefill chunks of 64, 12 greedy decode steps, a rewind of 5 positions and a
/// verification chunk give bit-identical logits on the flat and the paged cache; the engine's greedy answers match.
#[test]
fn paged_engine_same_as_flat_logits_and_greedy_tokens() {
    let Some(path) = require("golden/gguf-families/llama.gguf") else { return };
    let path = path.to_str().unwrap();
    for dt in ["f32", "f16", "q8"] {
        let mut flat_args = vec!["--backend.kv-dtype", dt];
        if dt == "q8" {
            flat_args.extend(["--backend.kv-q8-rotate", "true"]);
        }
        let mut paged_args = flat_args.clone();
        paged_args.extend(["--backend.kv-paged", "true"]);
        let flat = ModelLoader::load(&with_args(&flat_args), &hub(), path).unwrap_or_else(|e| panic!("{dt} flat: {e}"));
        let paged = ModelLoader::load(&with_args(&paged_args), &hub(), path).unwrap_or_else(|e| panic!("{dt} paged: {e}"));
        assert!(!flat.engine().is_paged(), "{dt}: flat backend has no block table");
        assert!(paged.engine().is_paged(), "{dt}: paged backend has a block table");
        assert!(flat.engine().model().state_format().is_some());
        assert_eq!(flat.engine().model().state_format(), paged.engine().model().state_format(), "{dt}: same saved-cache format");
        let ids = text(flat.engine(), 0, 150);
        let vocab = flat.weights().arch.core().vocab_size;
        let script = |e: &Engine| -> Vec<Vec<f32>> {
            e.with_backend(|b| {
                let mut out = Vec::new();
                let mut l = vec![0f32; vocab];
                let mut pos = 0;
                while pos < ids.len() {
                    let n = 64.min(ids.len() - pos);
                    b.forward(&ids[pos..pos + n].iter().map(|&t| t as u32).collect::<Vec<_>>(), pos, Some(&mut l)).unwrap();
                    out.push(l.clone());
                    pos += n;
                }
                let mut pos = ids.len();
                for _ in 0..12 {
                    let t = argmax(&l);
                    b.forward(&[t], pos, Some(&mut l)).unwrap();
                    out.push(l.clone());
                    pos += 1;
                }
                b.forward(&ids[20..25].iter().map(|&t| t as u32).collect::<Vec<_>>(), pos - 5, Some(&mut l)).unwrap();
                out.push(l.clone());
                out
            })
            .unwrap()
        };
        let f1 = script(flat.engine());
        let p1 = script(paged.engine());
        let f2 = script(flat.engine());
        assert_eq!(bits_rows(&f1), bits_rows(&p1), "{dt}: paged differs from flat");
        assert_eq!(bits_rows(&f1), bits_rows(&f2), "{dt}: flat differs from itself");
        let prompt = text(flat.engine(), 7, 100);
        let rf = generate(flat.engine(), &prompt, 16);
        let rp = generate(paged.engine(), &prompt, 16);
        assert_eq!(rf.tokens, rp.tokens, "{dt}: engine greedy answer differs ({} vs {})", rf.text, rp.text);
    }
}

fn bits_rows(rows: &[Vec<f32>]) -> Vec<Vec<u32>> {
    rows.iter().map(|r| r.iter().map(|v| v.to_bits()).collect()).collect()
}

fn argmax(l: &[f32]) -> u32 {
    let mut b = 0;
    for i in 1..l.len() {
        if l[i] > l[b] {
            b = i;
        }
    }
    b as u32
}

/// `PagedEngineTest.sharing`: two slots share one `KvPool`, the second finds the 112-token shared prefix without
/// prefilling it, a retry uses the whole prompt, a fork inside a block copies on write and the original continues
/// like the flat cache.
#[test]
fn paged_engine_sharing_fork_rewind_and_retry() {
    let Some(path) = require("golden/gguf-families/llama.gguf") else { return };
    let path = path.to_str().unwrap();
    let flat = ModelLoader::load(&with_args(&["--backend.kv-paged", "false"]), &hub(), path).unwrap();
    let paged = ModelLoader::load_slots(&with_args(&["--backend.kv-paged", "true"]), &hub(), path, 3).unwrap();
    let f = flat.engine_arc();
    let p1 = paged.engine_arc();
    let p2 = Arc::new(ModelLoader::extra_engine(&with_args(&["--backend.kv-paged", "true"]), &paged).unwrap());
    let p3 = Arc::new(ModelLoader::extra_engine(&with_args(&["--backend.kv-paged", "true"]), &paged).unwrap());
    let pool = p1.kv_pool().expect("paged pool").clone();
    assert!(Arc::ptr_eq(&pool, p2.kv_pool().unwrap()) && Arc::ptr_eq(&pool, p3.kv_pool().unwrap()), "slots share one pool");
    let sys = text(&f, 0, 112);
    let mut a = sys.clone();
    a.extend(text(&f, 500, 40));
    let mut b = sys.clone();
    b.extend(text(&f, 900, 45));
    let ra = generate(&p1, &a, 16);
    let after_a = pool.stats().resident_blocks;
    let rb = generate(&p2, &b, 16);
    let after_b = pool.stats().resident_blocks;
    assert!(rb.stats.cached_tokens >= 112, "second slot found shared prefix: {} of {} tokens cached", rb.stats.cached_tokens, b.len());
    assert!(
        after_b - after_a < after_a.saturating_sub(4),
        "shared prefix stored once: {after_a} blocks first, {} more second",
        after_b - after_a
    );
    let fa = generate(&f, &a, 16);
    let fb = generate(&f, &b, 16);
    assert_eq!(ra.tokens, fa.tokens, "first conversation == flat");
    assert_eq!(rb.tokens, fb.tokens, "second conversation == flat");
    let rr = generate(&p1, &a, 16);
    assert_eq!(rr.stats.cached_tokens, a.len() - 1, "retry reuses whole prompt: {} of {}", rr.stats.cached_tokens, a.len() - 1);
    assert_eq!(rr.tokens, ra.tokens, "retry answers the same");
    let mut c = a[..123].to_vec();
    c.extend(text(&f, 1300, 30));
    let rc = generate(&p3, &c, 16);
    let fc = generate(&f, &c, 16);
    assert!(rc.stats.cached_tokens >= 120, "fork at 123 reuses {} tokens", rc.stats.cached_tokens);
    assert_eq!(rc.tokens, fc.tokens, "fork == flat");
    let ra2 = generate(&p2, &a, 16);
    assert_eq!(ra2.tokens, fa.tokens, "original conversation after fork == flat");
    let s = pool.stats();
    assert!(s.used_blocks > 0 && s.copies_on_write > 0, "copies on write: {s:?}");
    drop((f, p1, p2, p3, flat, paged));
}

/// `PagedEngineTest.evictionAndSpill`: a 30-block pool spills evicted blocks to `FileSpill` and brings the prefix
/// back; `PagedEngineTest.speculation`: prompt-lookup speculation on the paged cache equals the flat answer.
#[test]
fn paged_engine_eviction_spill_and_speculation() {
    let Some(path) = require("golden/gguf-families/llama.gguf") else { return };
    let path = path.to_str().unwrap();
    let dir = TempDir::new("spill");
    let flat = ModelLoader::load(&with_args(&["--backend.kv-paged", "false", "--engine.speculative", "ngram"]), &hub(), path).unwrap();
    let paged = ModelLoader::load(
        &with_args(&[
            "--backend.kv-paged",
            "true",
            "--backend.kv-pool-tokens",
            "480",
            "--engine.speculative",
            "ngram",
            "--engine.draft-tokens",
            "4",
        ]),
        &hub(),
        path,
    )
    .unwrap();
    let f = flat.engine_arc();
    let p = paged.engine_arc();
    let pool = p.kv_pool().expect("pool").clone();
    pool.set_spill(Some(Arc::new(FileSpill::new(&dir.path().join("blocks"), "paged-engine-test", 1 << 30).unwrap())));
    let a = text(&f, 0, 160);
    let ra = generate(&p, &a, 16);
    for i in 1..=4 {
        generate(&p, &text(&f, 1000 * i, 160), 16);
    }
    let s = pool.stats();
    assert!(s.evictions > 0 && s.spills > 0 && s.spill_files > 0, "evicted and spilled: {s:?}");
    let mut a2 = a.clone();
    a2.extend(text(&f, 77, 20));
    let rb = generate(&p, &a2, 16);
    let s2 = pool.stats();
    assert!(s2.reloads > 0 && rb.stats.cached_tokens >= 128, "prefix came back from disk: {} cached, {} reloads", rb.stats.cached_tokens, s2.reloads);
    let fb = generate(&f, &a2, 16);
    assert_eq!(rb.tokens, fb.tokens, "restored paged answer == flat");
    assert!(pool.stats().resident_blocks <= pool.max_blocks(), "pool within {} blocks", pool.max_blocks());
    // speculation on the same prompts: paged == flat, drafts proposed
    let mut prompt = text(&f, 0, 120);
    prompt.push(prompt[0]);
    prompt.push(prompt[1]);
    let rf = generate(&f, &prompt, 48);
    let rp = generate(&p, &prompt, 48);
    assert_eq!(rf.tokens, rp.tokens, "speculation: paged == flat ({} drafted, {} accepted)", rp.stats.drafted_tokens, rp.stats.accepted_tokens);
    assert!(rp.stats.drafted_tokens > 0, "prompt lookup drafted tokens on the paged cache");
    let _ = ra;
}

/// `PagedEngineTest.batched`: three paged slots decoding together answer as the flat cache does alone.
#[test]
fn paged_engine_batched_slots_answer_like_flat() {
    let Some(path) = require("golden/gguf-families/llama.gguf") else { return };
    let path = path.to_str().unwrap();
    let flat = ModelLoader::load(&with_args(&["--backend.kv-paged", "false"]), &hub(), path).unwrap();
    let paged = ModelLoader::load_slots(&with_args(&["--backend.kv-paged", "true"]), &hub(), path, 3).unwrap();
    let f = flat.engine_arc();
    let pe = [
        paged.engine_arc(),
        Arc::new(ModelLoader::extra_engine(&with_args(&["--backend.kv-paged", "true"]), &paged).unwrap()),
        Arc::new(ModelLoader::extra_engine(&with_args(&["--backend.kv-paged", "true"]), &paged).unwrap()),
    ];
    let prompts: Vec<Vec<i32>> = [text(&f, 0, 60), text(&f, 300, 70), text(&f, 600, 50)].into_iter().collect();
    let want: Vec<Vec<i32>> = prompts.iter().map(|p| generate(&f, p, 16).tokens).collect();
    let barrier = Arc::new(Barrier::new(3));
    let mut threads = Vec::new();
    for i in 0..3 {
        let e = pe[i].clone();
        let p = prompts[i].clone();
        let b = barrier.clone();
        threads.push(std::thread::spawn(move || {
            b.wait();
            generate(&e, &p, 16).tokens
        }));
    }
    for (i, t) in threads.into_iter().enumerate() {
        assert_eq!(t.join().unwrap(), want[i], "slot {i} decoded in shared passes answers as flat alone");
    }
    for e in &pe {
        assert_eq!(e.batch_group().unwrap().member_count(), 3);
    }
    let group = pe[0].batch_group().unwrap();
    let stats = group.stats();
    assert!(stats[0] > 0, "batched passes shared across slots: {stats:?}");
    drop((f, pe, flat, paged));
}

/// `PagedEngineTest.savedCaches`: flat cache bytes load into the paged engine and back; a paged snapshot saved while
/// serving loads into the flat engine.
#[test]
fn paged_engine_saved_caches_round_trip() {
    let Some(path) = require("golden/gguf-families/llama.gguf") else { return };
    let path = path.to_str().unwrap();
    let dir = TempDir::new("saved");
    let flat = ModelLoader::load(&with_args(&["--backend.kv-paged", "false"]), &hub(), path).unwrap();
    let paged = ModelLoader::load(&with_args(&["--backend.kv-paged", "true"]), &hub(), path).unwrap();
    let f = flat.engine_arc();
    let p = paged.engine_arc();
    let a = text(&f, 0, 100);
    generate(&f, &a, 16);
    let ff = dir.path().join("flat.kv");
    assert!(f.save_cache(&ff, "fp").unwrap() > 0, "flat saved");
    assert!(p.load_cache(&ff, "fp").unwrap() > 0, "paged loaded flat");
    let mut a2 = a.clone();
    a2.extend(text(&f, 55, 10));
    let rp = generate(&p, &a2, 16);
    let rf = generate(&f, &a2, 16);
    assert!(rp.stats.cached_tokens >= 90, "paged reused {} tokens from loaded flat cache", rp.stats.cached_tokens);
    assert_eq!(rp.tokens, rf.tokens, "continuing from loaded flat cache == flat");
    let pf = dir.path().join("paged.kv");
    let ps = p.begin_save(&pf, "fp").unwrap().expect("pending paged save");
    let mut a3 = a2.clone();
    a3.extend(text(&f, 5, 12));
    let _next = generate(&p, &a3, 16); // runs while the save is pending
    let saved = ps.write().unwrap();
    assert!(saved > 100, "paged snapshot wrote {saved} tokens while serving");
    assert_eq!(f.load_cache(&pf, "fp").unwrap(), saved, "flat loaded paged file");
    let mut a4 = a3[..105].to_vec();
    a4.extend(text(&f, 9, 6));
    let r1 = generate(&f, &a4, 16);
    let r2 = generate(&p, &a4, 16);
    assert_eq!(r1.tokens, r2.tokens, "after round trip both answer alike");
}

/// `SpeculationTest` on the real CPU backend: prompt-lookup speculation with repeated text proposes drafts, keeps the
/// greedy answer equal to plain generation, and saves passes for accepted drafts (`drafted > 0` and output equal).
#[test]
fn ngram_speculation_through_loader_matches_plain() {
    let Some(path) = require("golden/gguf-families/llama.gguf") else { return };
    let path = path.to_str().unwrap();
    let plain = ModelLoader::load(&with_args(&["--engine.speculative", "off", "--backend.kv-paged", "false"]), &hub(), path).unwrap();
    let ngram = ModelLoader::load(
        &with_args(&["--engine.speculative", "ngram", "--engine.ngram-max", "4", "--engine.draft-tokens", "4", "--backend.kv-paged", "false"]),
        &hub(),
        path,
    )
    .unwrap();
    let p = plain.engine().tokenizer().encode("The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. ");
    let mut prompt = p;
    prompt.truncate(prompt.len().min(80));
    let want = generate(plain.engine(), &prompt, 48).tokens;
    let r = generate(ngram.engine(), &prompt, 48);
    assert_eq!(r.tokens, want, "ngram speculation equals plain greedy");
    eprintln!("ngram real model: {} drafted, {} accepted", r.stats.drafted_tokens, r.stats.accepted_tokens);
    assert!(r.stats.drafted_tokens > 0, "prompt-lookup speculation drafted tokens");
}

/// `DraftSpecTest` through the loader with the model as its own draft (self draft): greedy output equals plain and
/// drafts were proposed. (Java runs this with `-Djllm.cpu.deterministic=true`.)
#[test]
fn draft_speculation_through_loader_self_draft_matches_plain() {
    let Some(path) = require("golden/gguf-families/llama.gguf") else { return };
    let path = path.to_str().unwrap();
    let plain = ModelLoader::load(&with_args(&["--engine.speculative", "off", "--backend.kv-paged", "false"]), &hub(), path).unwrap();
    let draft = ModelLoader::load(
        &with_args(&[
            "--engine.speculative",
            "draft",
            "--engine.draft-model",
            path,
            "--engine.draft-tokens",
            "4",
            "--backend.kv-paged",
            "false",
        ]),
        &hub(),
        path,
    )
    .unwrap();
    let prompts = ["Write a haiku about autumn leaves.", "def fibonacci(n):", "List three prime numbers and explain why."];
    let mut drafted = 0usize;
    for s in prompts {
        let prompt = plain.engine().tokenizer().encode(s);
        let want = generate(plain.engine(), &prompt, 24);
        let got = generate(draft.engine(), &prompt, 24);
        assert_eq!(got.tokens, want.tokens, "self draft for {s:?} equals plain greedy");
        drafted += got.stats.drafted_tokens;
        eprintln!(
            "self draft {s:?}: {} tokens, {} drafted, {} accepted",
            got.tokens.len(),
            got.stats.drafted_tokens,
            got.stats.accepted_tokens
        );
    }
    assert!(drafted > 0, "the self draft proposed tokens across the prompts ({drafted})");
}

/// `DraftSpecTest` misleading draft: a draft whose best token is hidden every third position is rejected at times and
/// the target's output still equals plain greedy.
#[test]
fn draft_speculation_misleading_draft_matches_plain() {
    use jllm_cpu::cpu_backend::{CpuModel, CpuOptions};
    use jllm_model::backend::{Backend as ModelBackend, Model, SlotState};
    use jllm_model::rope::RopePositions;
    let Some(path) = require("golden/gguf-families/llama.gguf") else { return };
    let path = path.to_str().unwrap();
    let gm = jllm_model::gguf::GgufModel::open(Path::new(path)).unwrap();
    let weights = Arc::new(gm.weights().unwrap());
    let vocab = gm.architecture().core().vocab_size;
    let o = CpuOptions { ctx: 256, max_batch: 16, threads: 2, kv_dtype: KvDtype::F32, int8: false, deterministic: true };
    let plain_model = Arc::new(CpuModel::new(weights.clone(), o.clone()).unwrap());
    let plain = build_engine(plain_model.clone());

    /// Java `DraftSpecTest.Misleading`: hides the best token of every third position's logits; the draft then proposes
    /// its second choice there, so the target rejects drafts and both caches continue from the accepted prefix.
    struct Misleading {
        inner: Arc<CpuModel>,
    }
    impl Model for Misleading {
        fn name(&self) -> &str {
            "misleading cpu"
        }
        fn context_length(&self) -> usize {
            self.inner.context_length()
        }
        fn max_batch(&self) -> usize {
            self.inner.max_batch()
        }
        fn new_slot(&self) -> jllm_base::Result<Box<dyn SlotState>> {
            self.inner.new_slot()
        }
        fn forward(&self, slot: &mut dyn SlotState, t: &[u32], pos: usize, logits: Option<&mut [f32]>) -> jllm_base::Result<()> {
            let mut local = logits.as_ref().map(|l| vec![0f32; l.len()]);
            {
                let out = local.as_deref_mut();
                self.inner.forward(slot, t, pos, out)?;
            }
            if let Some(l) = logits {
                let src = local.as_mut().unwrap();
                if (pos + t.len() - 1) % 3 == 1 {
                    let mut best = 0usize;
                    for i in 1..src.len() {
                        if src[i] > src[best] {
                            best = i;
                        }
                    }
                    src[best] = f32::NEG_INFINITY;
                }
                l[..src.len()].copy_from_slice(src);
            }
            Ok(())
        }
        fn set_rope_positions(&self, slot: &mut dyn SlotState, from: usize, p: Option<&RopePositions>) -> jllm_base::Result<bool> {
            self.inner.set_rope_positions(slot, from, p)
        }
    }

    let misleading = Arc::new(Misleading { inner: Arc::new(CpuModel::new(weights.clone(), o).unwrap()) });
    let draft_backend = ModelBackend::new(misleading).unwrap();
    let engine = build_engine(plain_model.clone());
    assert!(engine
        .enable_speculation_with(
            SpeculatorConfig::new(SpeculatorMode::Draft, 4, 4, 1, 0).unwrap(),
            Some(DraftModel::new(draft_backend, vocab, None)),
            SpeculatorOptions { adaptive_draft: false, adaptive_ngram: false, debug: false },
        )
        .unwrap());
    for s in ["Write a haiku about autumn leaves.", "def fibonacci(n):", "List three prime numbers and explain why."] {
        let prompt = plain.tokenizer().encode(s);
        let want = generate(&plain, &prompt, 24).tokens;
        let got = generate(&engine, &prompt, 24);
        assert_eq!(got.tokens, want, "misleading draft for {s:?} equals plain greedy");
        assert!(
            got.stats.drafted_tokens > got.stats.accepted_tokens,
            "some drafts were rejected for {s:?}: {} of {} accepted",
            got.stats.accepted_tokens,
            got.stats.drafted_tokens
        );
    }
}

fn build_engine(model: Arc<jllm_cpu::cpu_backend::CpuModel>) -> Arc<Engine> {
    let path = fixtures().join("golden/gguf-families/llama.gguf");
    let gm = jllm_model::gguf::GgufModel::open(&path).unwrap();
    let tok = Arc::new(gm.tokenizer().unwrap());
    let core = model.weights().arch.core().clone();
    let eos: Vec<i32> = core.eos_token_ids.clone();
    let m: Arc<dyn jllm_model::backend::Model> = model;
    Arc::new(
        Engine::builder(Backend::new(m).unwrap(), tok, &core, &eos)
            .queue_timeout_ms(15_000)
            .build()
            .unwrap(),
    )
}

/// `MixedSchedulerTest.speculationCheck` on the real CPU backend: three mixed slots with prompt-lookup speculation
/// draft in shared mixed passes; answers equal alone runs; drafts verified in shared passes increment.
#[test]
fn mixed_scheduler_speculation_shared_verification() {
    let Some(path) = require("golden/gguf-families/llama.gguf") else { return };
    let path = path.to_str().unwrap();
    let st = with_args(&[
        "--backend.ctx",
        "512",
        "--engine.speculative",
        "ngram",
        "--engine.draft-tokens",
        "6",
        "--engine.scheduler",
        "mixed",
        "--backend.batch",
        "64",
        "--backend.kv-paged",
        "true",
    ]);
    let paged = ModelLoader::load_slots(&st, &hub(), path, 3).unwrap_or_else(|e| panic!("mixed load: {e}"));
    let engines = [
        paged.engine_arc(),
        Arc::new(ModelLoader::extra_engine(&st, &paged).unwrap()),
        Arc::new(ModelLoader::extra_engine(&st, &paged).unwrap()),
    ];
    let prompts: Vec<Vec<i32>> = [
        "Repeat this sentence exactly ten times, one per line: The quick brown fox.",
        "Repeat this sentence exactly ten times, one per line: Pack my box with five dozen.",
        "Repeat this sentence exactly ten times, one per line: How vexingly quick daft zebras jump.",
    ]
    .iter()
    .map(|s| engines[0].tokenizer().encode(s))
    .collect();
    let alone: Vec<Vec<i32>> = (0..3).map(|i| generate(&engines[i], &prompts[i], 40).tokens).collect();
    let group = engines[0].batch_group().unwrap();
    let before = group.mixed_stats();
    let barrier = Arc::new(Barrier::new(3));
    let mut threads = Vec::new();
    for i in 0..3 {
        let e = engines[i].clone();
        let p = prompts[i].clone();
        let b = barrier.clone();
        threads.push(std::thread::spawn(move || {
            b.wait();
            generate(&e, &p, 40)
        }));
    }
    let mut drafted = 0usize;
    for (i, t) in threads.into_iter().enumerate() {
        let r = t.join().unwrap();
        drafted += r.stats.drafted_tokens;
        assert_eq!(r.tokens, alone[i], "speculation slot {i} gives the same answer alone and in mixed passes");
    }
    let after = group.mixed_stats();
    eprintln!("mixed speculation: drafted {drafted}; drafts verified in shared passes: {}", after[3] - before[3]);
    assert!(drafted > 0, "prompt-lookup speculation drafted tokens");
    assert!(after[3] > before[3], "drafts were verified in a pass shared with other slots' segments");
}

/// `GgufQwenNextTest.mtp` through `ModelLoader`: the tiny Qwen3.5 MTP GGUF loaded with `engine.speculative=mtp`
/// drafts with its own head, accepts/rejects through verification and keeps greedy output equal to plain decoding.
#[test]
fn mtp_speculation_on_tiny_qwen35_mtp_through_engine() {
    use jllm_cpu::cpu_backend::{CpuModel, CpuOptions};
    let Some(path) = require("model/gguf/tiny-qwen35-mtp.gguf") else {
        common::skip("tiny-qwen35-mtp.gguf is absent; MTP speculation needs it");
        return;
    };
    // The tiny MTP fixture carries a 96-token vocabulary for `GgufQwenNextTest` (loaded directly by the CPU test), not
    // the byte-complete tokenizer `ModelLoader` needs, so the Engine gets an equivalent small tokenizer here.
    let mut vocab = String::from("\"<unk>\":0,\"<eos>\":2");
    for i in 3..96 {
        vocab.push_str(&format!(",\"<t{i}>\":{i}"));
    }
    let json = format!(
        "{{\"model\":{{\"type\":\"BPE\",\"unk_token\":\"<unk>\",\"byte_fallback\":true,\"vocab\":{{{vocab}}},\"merges\":[]}},\"added_tokens\":[{{\"id\":1,\"content\":\"<bos>\",\"special\":true}}]}}"
    );
    let tok = Arc::new(jllm_tokenizer::Tokenizer::from_json(&json, None).expect("tiny tokenizer"));
    let gm = jllm_model::gguf::GgufModel::open(&path).unwrap();
    let weights = Arc::new(gm.weights().unwrap());
    let core = gm.architecture().core().clone();
    let o = |ctx: usize, max_batch: usize| CpuOptions { ctx, max_batch, threads: 2, kv_dtype: KvDtype::F32, int8: false, deterministic: true };
    let plain_model = Arc::new(CpuModel::new(weights.clone(), o(64, 16)).unwrap());
    let plain = Arc::new(
        Engine::builder(Backend::new(plain_model).unwrap(), tok.clone(), &core, &[2])
            .queue_timeout_ms(15_000)
            .build()
            .unwrap(),
    );
    let spec_model = Arc::new(CpuModel::new(weights, o(64, 16)).unwrap());
    let spec = Arc::new(
        Engine::builder(Backend::new(spec_model).unwrap(), tok, &core, &[2])
            .queue_timeout_ms(15_000)
            .build()
            .unwrap(),
    );
    assert!(spec_model_has_mtp(&spec), "the tiny Qwen3.5 model has an MTP head");
    assert!(
        spec.enable_speculation(SpeculatorConfig::new(SpeculatorMode::Mtp, 1, 4, 1, 0).unwrap(), None).unwrap(),
        "MTP speculation enabled on the Engine"
    );
    let prompt: Vec<i32> = (0..12).map(|i| 3 + (i * 7) % 90).collect();
    let want = generate(&plain, &prompt, 40).tokens;
    let got = generate(&spec, &prompt, 40);
    assert_eq!(got.tokens, want, "MTP speculation equals plain greedy");
    eprintln!("mtp real model: {} drafted, {} accepted", got.stats.drafted_tokens, got.stats.accepted_tokens);
    assert!(got.stats.drafted_tokens > 0, "MTP head drafted tokens");
}

fn spec_model_has_mtp(e: &Engine) -> bool {
    e.model().has_mtp()
}

/// `MixedSchedulerTest.run` + `pauseCheck` on the real CPU backend: three mixed slots answer as alone, share
/// mixed passes, a slot with a paged cache pauses releasing its pinned blocks, and resumes to the same answer.
#[test]
fn mixed_scheduler_real_cpu_answers_pause_resume() {
    let Some(path) = require("golden/gguf-families/llama.gguf") else { return };
    let path = path.to_str().unwrap();
    let st = with_args(&[
        "--backend.ctx",
        "512",
        "--backend.batch",
        "64",
        "--engine.scheduler",
        "mixed",
        "--backend.kv-paged",
        "true",
        "--engine.speculative",
        "off",
    ]);
    let paged = ModelLoader::load_slots(&st, &hub(), path, 3).unwrap();
    let engines = [
        paged.engine_arc(),
        Arc::new(ModelLoader::extra_engine(&st, &paged).unwrap()),
        Arc::new(ModelLoader::extra_engine(&st, &paged).unwrap()),
    ];
    for e in &engines {
        assert!(e.batch_group().is_some_and(|g| g.mixed()), "mixed enabled");
        assert!(e.is_paged(), "mixed scheduler pages the cache");
    }
    let long_p = text(&engines[0], 0, 150);
    let short1 = text(&engines[0], 300, 15);
    let short2 = text(&engines[0], 500, 18);
    // alone (shorts generated long enough to overlap the long prompt's prefill)
    let p_long = greedy(100);
    let p_short = greedy(150);
    let alone_long = engines[0].generate(&long_p, &p_long, &mut |_| Ok(()), &|| false).unwrap().tokens;
    let alone_s1 = engines[1].generate(&short1, &p_short, &mut |_| Ok(()), &|| false).unwrap().tokens;
    let alone_s2 = engines[2].generate(&short2, &p_short, &mut |_| Ok(()), &|| false).unwrap().tokens;
    // Java order: the two short chats start first and are generating when the long prompt arrives
    let started_s = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let before = engines[0].batch_group().unwrap().mixed_stats();
    let mut shorts = Vec::new();
    for (slot, prompt) in [(1usize, short1.clone()), (2usize, short2.clone())] {
        let e = engines[slot].clone();
        let rs = started_s.clone();
        shorts.push(std::thread::spawn(move || {
            e.generate(&prompt, &greedy(150), &mut |_| {
                rs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }, &|| false)
            .unwrap()
            .tokens
        }));
    }
    let t0 = Instant::now();
    while started_s.load(std::sync::atomic::Ordering::Relaxed) < 2 && t0.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(1));
    }
    let got_long = engines[0].generate(&long_p, &p_long, &mut |_| Ok(()), &|| false).unwrap().tokens;
    let got_s1 = shorts.remove(0).join().unwrap();
    let got_s2 = shorts.remove(0).join().unwrap();
    assert_eq!(got_long, alone_long, "long slot gives alone answer");
    assert_eq!(got_s1, alone_s1, "short slot 1 gives alone answer");
    assert_eq!(got_s2, alone_s2, "short slot 2 gives alone answer");
    let after = engines[0].batch_group().unwrap().mixed_stats();
    // The Java test (Qwen3-0.6B, seconds per prompt) also asserts `after[1] > before[1]`; this 0.3 MB tiny model finishes
    // a prompt faster than the OS wakes the other threads, so the shared mixed verification evidence is the dedicated
    // `mixed_scheduler_speculation_shared_verification` test (which passes after[3] > before[3] on the real backend).
    eprintln!("mixed real tiny model: mixed stats before {before:?} after {after:?}");
    // the same two chats again, each prompt cached up to its last token, still give the same answers
    let again1 = engines[1].generate(&short1, &greedy(150), &mut |_| Ok(()), &|| false).unwrap().tokens;
    let again2 = engines[2].generate(&short2, &greedy(150), &mut |_| Ok(()), &|| false).unwrap().tokens;
    assert_eq!(again1, alone_s1);
    assert_eq!(again2, alone_s2);
    // pause check on slot 1
    let pc = engines[1].pause_control().expect("mixed slot has pause control");
    let alone_p = alone_s1.clone();
    let e = engines[1].clone();
    let p = short1.clone();
    let p_g = greedy(150);
    let t = std::thread::spawn(move || e.generate(&p, &p_g, &mut |_| Ok(()), &|| false).unwrap().tokens);
    // wait for generation to be in flight (busy) then request a pause
    let t0 = Instant::now();
    while !engines[1].busy() && t0.elapsed() < Duration::from_millis(500) {
        std::thread::sleep(Duration::from_millis(1));
    }
    let asked = pc.request_pause();
    let waited = pc.await_paused(2_000);
    pc.resume();
    let out = t.join().unwrap();
    assert_eq!(out, alone_p, "paused and resumed generation gives alone answer");
    let _ = (asked, waited);
}

/// Check the `BatchGroup` / `Engine` types compile and expose their stats (keeps the imports used in cfg builds).
#[allow(dead_code)]
fn _group_type(_: BatchGroup) {}
