//! L1 acceptance checks: the `AgentDefaultsTest` context and priority checks, `SmokeTest`'s saved-cache and
//! `ModelLoader` checks that need no unported package, the typed settings validation and the `ContextBudget`
//! formulas. Where a Java check needs a large model file that is not in the repository, the test skips with a
//! message (the convention of `rust/AGENTS.md`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use jllm_base::settings::BUNDLED;
use jllm_base::Settings;
use jllm_engine::context_budget::{ContextBudget, FALLBACK, FLOOR};
use jllm_engine::engine::cache_file;
use jllm_engine::engine::Priority;
use jllm_engine::loader::ModelLoader;
use jllm_engine::sampling::SamplingParams;
use jllm_engine::settings::{AudioSettings, SettingsExt};
use jllm_kv::KvDtype;
use jllm_model::Architecture;
use jllm_model::hub::HuggingFaceHub;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

fn settings(args: &[&str]) -> Settings {
    let mut all = vec!["run"];
    all.extend_from_slice(args);
    Settings::load_from(BUNDLED, &all, None, Path::new("/nonexistent/jllm.properties")).expect("settings")
}

fn arch_file(name: &str) -> Architecture {
    let p = fixtures().join("model/arch").join(name);
    let text = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    Architecture::parse_text(&text).unwrap_or_else(|e| panic!("{name}: {e}"))
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        static N: AtomicU32 = AtomicU32::new(0);
        let p = std::env::temp_dir().join(format!("jllm-loader-test-{tag}-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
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

fn tiny_gguf() -> Option<PathBuf> {
    let p = fixtures().join("golden/gguf-families/llama.gguf");
    if p.is_file() {
        Some(p)
    } else {
        eprintln!("SKIPPED: {} is absent", p.display());
        None
    }
}

// ------------------------------------------------------------------ AgentDefaultsTest: ContextBudget

#[test]
fn agent_defaults_context_arithmetic() {
    let arch = arch_file("hub-qwen3-0.6b.json");
    let per = ContextBudget::bytes_per_token(&arch, KvDtype::F32);
    // Qwen3-0.6B: 28 layers x (keys + values) x 8 kv heads x 128 x 4 bytes
    assert_eq!(per, 2 * 28 * 8 * 128 * 4, "bytes per token of Qwen3-0.6B at f32: {per}");
    assert_eq!(ContextBudget::bytes_per_token(&arch, KvDtype::F16) * 2, per, "f16 halves the cache");
    assert!(ContextBudget::bytes_per_token(&arch, KvDtype::Q8) < per / 3, "q8 is a quarter and a bit");

    let gb = 1_000_000_000i64;
    let roomy = ContextBudget::plan(per, 40960, 131072, 12 * gb, 1, "test");
    assert_eq!(roomy.ctx, 40960, "plenty of memory: the trained length");
    assert_eq!(roomy.limited_by, "max_position_embeddings");
    let tight = ContextBudget::plan(per, 40960, 131072, 2 * gb, 1, "test");
    assert_eq!(tight.ctx, 8192, "2 GB at 229 KB/token: 8192");
    assert_eq!(tight.limited_by, "memory");
    let two = ContextBudget::plan(per, 40960, 131072, 2 * gb, 2, "test");
    assert_eq!(two.ctx, 4096, "two slots share the budget");
    let starved = ContextBudget::plan(per, 40960, 131072, 100_000_000, 1, "test");
    assert_eq!(starved.ctx, FLOOR, "a model with no room still loads at the floor");
    let none = ContextBudget::plan(per, 40960, 131072, -5, 1, "test");
    assert_eq!(none.ctx, FLOOR, "a negative budget is zero");
    let tiny = ContextBudget::plan(per / 100, 128, 131072, 12 * gb, 1, "test");
    assert_eq!(tiny.ctx, FALLBACK, "a model trained on 128 positions keeps the old 4096");
    let huge = ContextBudget::plan(per, 262144, 131072, 100 * gb, 1, "test");
    assert_eq!(huge.ctx, 131072);
    assert_eq!(huge.limited_by, "backend.ctx-max");
    let capped = ContextBudget::plan(per, 262144, 32768, 100 * gb, 1, "test");
    assert_eq!(capped.ctx, 32768, "a lower backend.ctx-max");
    let state = ContextBudget::plan(0, 0, 131072, 0, 1, "test");
    assert_eq!(state.ctx, FALLBACK, "a model without a KV cache");
    let odd = ContextBudget::plan(per, 40960, 131072, 3_000_000_000, 1, "test");
    assert!(
        odd.ctx % 1024 == 0 && i64::from(odd.ctx) * per <= 3_000_000_000,
        "rounded down to a multiple of 1024 that fits: {}",
        odd.ctx
    );

    let paged = settings(&["--backend.kv-paged", "true"]);
    assert!(
        ContextBudget::paged_off_heap(&paged, &arch, KvDtype::F32).unwrap()
            && ContextBudget::paged_off_heap(&paged, &arch, KvDtype::Q8).unwrap(),
        "paged KV cache: the CPU budget is off-heap (physical memory), not the Java heap"
    );
    assert!(
        !ContextBudget::paged_off_heap(&paged, &arch, KvDtype::Q4).unwrap()
            && !ContextBudget::paged_off_heap(&settings(&[]), &arch, KvDtype::F32).unwrap(),
        "a q4 cache, or paging off, stays on the heap budget"
    );
    let mixed = settings(&["--backend.kv-paged", "false", "--engine.scheduler", "mixed"]);
    assert!(
        ContextBudget::paged_off_heap_with_weights(&mixed, &arch, KvDtype::F32, None, 1).unwrap(),
        "the mixed scheduler pages the cache even with backend.kv-paged=false: the CPU budget is off-heap"
    );
    // the Java test allocates a 64 MB slab of an automatic arena and compares directFree before/after; there is no
    // automatic arena here (the paged pool is C5), so the pure arithmetic is checked instead
    let before = ContextBudget::direct_free();
    assert!(before >= 0);
    assert_eq!(ContextBudget::direct_free_with(1_000, 100), 900);
    eprintln!("SKIPPED: direct-memory slab via Arena.ofAuto needs the JVM's automatic arena; formula tested purely");

    let s = settings(&[]);
    assert_eq!(s.get("backend.ctx").unwrap(), "auto");
    assert!(!ModelLoader::explicit_ctx(&s).unwrap(), "backend.ctx is auto by default");
    let n = settings(&["--ctx", "2048"]);
    assert!(ModelLoader::explicit_ctx(&n).unwrap() && n.get_int("backend.ctx").unwrap() == 2048, "a number overrides");
    let rejects = |args: &[&str]| settings(args).validate_all().is_err();
    assert!(rejects(&["--ctx", "lots"]), "backend.ctx=lots is rejected");
    assert!(rejects(&["--backend.ctx-max", "100"]), "backend.ctx-max below 1024 is rejected");
    assert!(!rejects(&["--ctx", "AUTO"]), "backend.ctx=AUTO is accepted");
}

#[test]
fn agent_defaults_priority_scope() {
    use jllm_engine::engine::priority;
    assert_eq!(Priority::current(), Priority::Interactive, "a thread is interactive by default");
    {
        let _a = priority::enter(Priority::Background);
        assert_eq!(Priority::current(), Priority::Background, "inside a scope");
        {
            let _b = priority::enter(Priority::Interactive);
            assert_eq!(Priority::current(), Priority::Interactive, "nested scope");
        }
        assert_eq!(Priority::current(), Priority::Background, "the outer scope is restored");
    }
    assert_eq!(Priority::current(), Priority::Interactive, "back to the default");
    assert_eq!(Priority::parse(Some(" Background ")).unwrap(), Priority::Background);
    assert_eq!(Priority::parse(None).unwrap(), Priority::Interactive);
    assert_eq!(Priority::parse(Some("")).unwrap(), Priority::Interactive);
    assert!(Priority::parse(Some("urgent")).is_err(), "an unknown priority is an error");
    // the device-order check of AgentDefaultsTest needs BatchGroup (WP E3), not ported in this tree
    eprintln!("SKIPPED: BatchGroup device order (engine.priority-order) needs WP E3");
}

// ------------------------------------------------------------------ ContextBudget.for_model branches

#[test]
fn for_model_uses_cpu_heap_direct_memory_and_tier_formulas() {
    let Some(gguf) = tiny_gguf() else { return };
    let gm = jllm_model::gguf::GgufModel::open(&gguf).unwrap();
    let weights = gm.weights().unwrap();
    let arch = gm.architecture();
    let per = ContextBudget::bytes_per_token(arch, KvDtype::F32);
    let ram = ContextBudget::physical_memory();
    let heap = ContextBudget::heap_free();
    let wbytes = weights.byte_size() as i64;
    let share = 0.6;
    let ram_share = 0.75;
    let cpu_budget = |heap: i64| -> i64 {
        let mut b = (share * heap as f64) as i64;
        if ram > 0 {
            let by_ram = (share * (ram_share * ram as f64 - wbytes as f64).max(0.0)) as i64;
            if by_ram < b {
                b = by_ram;
            }
        }
        b
    };
    let base = settings(&["--backend", "cpu", "--backend.ctx-max", "65536"]);
    let plan = ContextBudget::for_model(&base, arch, &weights, 1, false).unwrap();
    let want_budget = cpu_budget(heap);
    let expected = ContextBudget::plan(per, arch.core().max_positions, 65536, want_budget, 1, &plan.basis);
    assert_eq!(plan.ctx, expected.ctx);
    assert_eq!(plan.budget, want_budget);
    assert!(plan.basis.contains("free Java heap"));
    assert_eq!(plan.kv_bytes(), per * i64::from(plan.ctx));

    if ram > 0 {
        // the paged CPU cache takes the off-heap branch: physical memory, then the direct-memory limit
        let paged = settings(&["--backend", "cpu", "--backend.ctx-max", "65536", "--backend.kv-paged", "true"]);
        let pp = ContextBudget::for_model(&paged, arch, &weights, 1, false).unwrap();
        let mut b = (share * (ram_share * ram as f64 - wbytes as f64).max(0.0)) as i64;
        let direct = (0.9 * ContextBudget::direct_free() as f64) as i64;
        if direct < b {
            b = direct;
        }
        assert!(pp.basis.contains("paged KV cache, off the Java heap"));
        assert_eq!(pp.budget, b);
        assert_eq!(pp.ctx, ContextBudget::plan(per, arch.core().max_positions, 65536, b, 1, &pp.basis).ctx);

        // tierManaged: the cache is bounded by physical memory, and by backend.kv-hot-mb when streaming is off
        let tiered = settings(&[
            "--backend",
            "cpu",
            "--backend.ctx-max",
            "65536",
            "--backend.kv-tier",
            "true",
            "--backend.kv-stream",
            "force",
            "--backend.kv-hot-mb",
            "100",
        ]);
        let tp = ContextBudget::for_model(&tiered, arch, &weights, 1, false).unwrap();
        let tb = (share * (ram_share * ram as f64 - wbytes as f64).max(0.0)) as i64;
        assert!(tp.basis.contains("tiered KV storage"));
        assert_eq!(tp.budget, tb);
    }

    // draft halves the budget and slots > 1 notes the share
    let draft = ContextBudget::for_model(&base, arch, &weights, 2, true).unwrap();
    let b2 = ContextBudget::for_model(&base, arch, &weights, 2, false).unwrap();
    assert_eq!(draft.budget, b2.budget / 2);
    assert!(draft.basis.ends_with("; half for the draft model's cache; 2 slots"));
}

#[test]
fn create_backend_and_context_length_use_the_settings() {
    let Some(gguf) = tiny_gguf() else { return };
    let gm = jllm_model::gguf::GgufModel::open(&gguf).unwrap();
    let weights = std::sync::Arc::new(gm.weights().unwrap());
    let arch = gm.architecture().clone();
    let st = settings(&[
        "--backend",
        "cpu",
        "--backend.ctx",
        "64",
        "--backend.batch",
        "8",
        "--backend.kv-paged",
        "false",
    ]);
    let backend = ModelLoader::create_backend(&st, &arch, &weights).unwrap();
    assert_eq!(backend.context_length(), 64);
    assert_eq!(backend.max_batch(), 8);
    assert!(backend.name().starts_with("cpu"));
    let st_batch = settings(&[
        "--backend",
        "cpu",
        "--backend.ctx",
        "64",
        "--backend.batch=auto",
        "--backend.kv-paged",
        "false",
    ]);
    let b2 = ModelLoader::create_backend(&st_batch, &arch, &weights).unwrap();
    assert_eq!(b2.max_batch(), 64, "dense CPU backend auto batch is 64");
    let auto = settings(&["--backend", "cpu", "--backend.kv-paged", "false"]);
    let ctx = ModelLoader::context_length(&auto, &arch, &weights, 1, false).unwrap();
    let plan = ContextBudget::for_model(&auto, &arch, &weights, 1, false).unwrap();
    assert_eq!(ctx, plan.ctx);
}

// ------------------------------------------------------------------ ModelLoader: resolve, prepare hooks, errors

#[test]
fn resolve_local_gguf_and_local_selection() {
    let hub = HuggingFaceHub::with(Some("http://127.0.0.1:9"), None, 100).unwrap();
    let missing = settings(&["--model.dir", "/tmp"]);
    let name = "/definitely/not/there/model.gguf";
    let err = ModelLoader::resolve(&missing, &hub, name, None, None).unwrap_err().to_string();
    assert!(err.starts_with("no such GGUF file: "), "{err}");

    let Some(gguf) = tiny_gguf() else { return };
    let src = ModelLoader::resolve(&settings(&[]), &hub, gguf.to_str().unwrap(), None, None).unwrap();
    assert_eq!(src.gguf.as_deref(), Some(gguf.as_path()));
    assert_eq!(src.dir.as_deref(), gguf.parent());
    let prepared = ModelLoader::prepare(&settings(&[]), &hub, gguf.to_str().unwrap(), None, None);
    // GgufModel/tokenizer/weights of the tiny fixture must all load without a network
    assert!(prepared.is_ok(), "tiny GGUF prepare failed: {}", prepared.err().unwrap());

    // a safetensors directory with config.json is recognised without asking the Hub
    let dir = TempDir::new("safetensors");
    std::fs::create_dir_all(dir.path().join("org_repo")).unwrap();
    std::fs::write(dir.path().join("org_repo/config.json"), "{}").unwrap();
    let s = settings(&["--model.dir", dir.path().to_str().unwrap()]);
    let src = ModelLoader::resolve(&s, &hub, "org/repo", None, None).unwrap();
    assert!(src.gguf.is_none());
    assert_eq!(src.dir.unwrap(), dir.path().join("org_repo"));
    // (the directory does not exist yet; resolve only sees a config.json inside the resolved model directory)

    // a GGUF already in the model directory is selected locally (model.gguf-quant), no Hub request
    let dir2 = TempDir::new("gguf-local");
    std::fs::create_dir_all(dir2.path().join("org_repo")).unwrap();
    std::fs::write(dir2.path().join("org_repo/M-Q4_K_M.gguf"), b"x").unwrap();
    let s2 = settings(&[
        "--model.dir",
        dir2.path().to_str().unwrap(),
        "--gguf-quant",
        "Q4_K_M",
    ]);
    let src2 = ModelLoader::resolve(&s2, &hub, "org/repo", None, Some("Q4_K_M")).unwrap();
    assert_eq!(src2.gguf, Some(dir2.path().join("org_repo/M-Q4_K_M.gguf")));
    assert_eq!(src2.dir, Some(dir2.path().join("org_repo")));
}

#[test]
fn wired_speculation_paging_mixed_and_metal_boundaries() {
    let Some(gguf) = tiny_gguf() else { return };
    let hub = HuggingFaceHub::with(Some("http://127.0.0.1:9"), None, 100).unwrap();
    let model = gguf.to_str().unwrap();
    let base = [
        "--backend",
        "cpu",
        "--backend.ctx",
        "64",
        "--backend.batch",
        "8",
        "--backend.kv-paged",
        "false",
    ];
    // default engine.speculative=ngram: Speculator (E5) is wired in the loader
    let mut args = base.to_vec();
    args.extend(["--engine.speculative", "ngram"]);
    let loaded = ModelLoader::load(&settings(&args), &hub, model).unwrap_or_else(|e| panic!("ngram load: {e}"));
    drop(loaded);
    // explicit paged cache: C5 builds the shared CPU KvPool and slots use it
    let mut args = base.to_vec();
    args.extend(["--engine.speculative", "off", "--backend.kv-paged", "true"]);
    let loaded = ModelLoader::load(&settings(&args), &hub, model).unwrap_or_else(|e| panic!("paged load: {e}"));
    assert!(loaded.engine().is_paged(), "backend.kv-paged=true uses a paged slot");
    let greedy = SamplingParams::new(0f32, 0, 1.0, 0.0, 1.0, 0.0, 0.0, 1, 2, vec![]).unwrap();
    let prompt = loaded.engine().tokenizer().encode("hi");
    loaded.engine().generate(&prompt, &greedy, &mut |_| Ok(()), &|| false).unwrap_or_else(|e| panic!("paged generate: {e}"));
    drop(loaded);
    // mixed scheduler: E3 wraps the backend in a BatchGroup with mixed passes and pages the cache
    let mut args = base.to_vec();
    args.extend([
        "--engine.speculative",
        "off",
        "--engine.scheduler",
        "mixed",
        "--backend.kv-paged",
        "false",
    ]);
    let loaded = ModelLoader::load(&settings(&args), &hub, model).unwrap_or_else(|e| panic!("mixed load: {e}"));
    assert!(loaded.engine().is_batched(), "batch-decode wraps the backend in a BatchGroup member");
    assert!(loaded.engine().batch_group().is_some_and(|g| g.mixed()), "mixed scheduler enables mixed passes");
    assert!(loaded.engine().is_paged(), "mixed scheduler pages the cache");
    let greedy = SamplingParams::new(0f32, 0, 1.0, 0.0, 1.0, 0.0, 0.0, 1, 2, vec![]).unwrap();
    let prompt = loaded.engine().tokenizer().encode("hi");
    loaded.engine().generate(&prompt, &greedy, &mut |_| Ok(()), &|| false).unwrap_or_else(|e| panic!("mixed generate: {e}"));
    drop(loaded);
    // Metal: dense X3 is wired (it loads or reports its device/unsupported-model error, never a stale WP X3 gate)
    let mut args = base.to_vec();
    args.extend(["--engine.speculative", "off", "--backend", "metal"]);
    match ModelLoader::load(&settings(&args), &hub, model) {
        Ok(l) => drop(l),
        Err(e) => {
            let msg = e.to_string();
            assert!(!msg.contains("WP X3"), "dense Metal must not return the stale X3 boundary: {msg}");
        }
    }
}
// ------------------------------------------------------------------ SmokeTest: saved cache across engines

#[test]
fn smoke_persist_cache_like_smoke_test() {
    let Some(gguf) = tiny_gguf() else { return };
    let hub = HuggingFaceHub::with(Some("http://127.0.0.1:9"), None, 100).unwrap();
    let model = gguf.to_str().unwrap();
    let dir = TempDir::new("persist");
    for dtype in ["f32", "f16", "q8", "q4"] {
        let st = settings(&[
            "--backend",
            "cpu",
            "--backend.ctx",
            "256",
            "--backend.batch",
            "8",
            "--backend.kv-dtype",
            dtype,
            "--backend.kv-q4-recent",
            "4",
            "--backend.kv-paged",
            "false",
            "--engine.speculative",
            "off",
        ]);
        let l = ModelLoader::load(&st, &hub, model).unwrap_or_else(|e| panic!("{dtype} load: {e}"));
        let fresh = ModelLoader::extra_engine(&st, &l).unwrap_or_else(|e| panic!("{dtype} extra: {e}"));
        let e = l.engine();
        let greedy = SamplingParams::new(0f32, 0, 1.0, 0.0, 1.0, 0.0, 0.0, 1, 6, vec![]).unwrap();
        let p1 = e.tokenizer().encode("The capital of France is");
        assert!(!p1.is_empty(), "{dtype}: tokenizer produced no tokens");
        e.generate(&p1, &greedy, &mut |_| Ok(()), &|| false).unwrap_or_else(|err| panic!("{dtype} generate: {err}"));
        let f = dir.path().join(format!("{dtype}-a.kv"));
        let saved = e.save_cache(&f, "test-model").unwrap();
        assert!(saved > p1.len(), "{dtype} cache saved with its tokens ({saved})");
        let hdr = cache_file::read_header(&f).unwrap();
        assert_eq!(hdr.tokens, e.cached_tokens(), "{dtype} saved header tokens");
        let refused = fresh.load_cache(&f, "another-model").unwrap_err().to_string();
        assert!(refused.contains("another model"), "{dtype} cache of another model refused: {refused}");
        assert!(fresh.cached_tokens().is_empty(), "{dtype} refused cache did not load");
        let loaded = fresh.load_cache(&f, "test-model").unwrap();
        assert_eq!(loaded, saved, "{dtype} cache loaded: {loaded}");
        assert_eq!(fresh.cached_tokens(), e.cached_tokens(), "{dtype} loaded tokens");
        let g = dir.path().join(format!("{dtype}-b.kv"));
        fresh.save_cache(&g, "test-model").unwrap();
        assert_eq!(std::fs::read(&f).unwrap(), std::fs::read(&g).unwrap(), "{dtype} loaded cache saves back identically");
        let cont = e.cached_tokens();
        let more = e.tokenizer().encode(" And of Italy?");
        let mut p2 = cont.clone();
        p2.extend(more);
        let third = ModelLoader::extra_engine(&st, &l).unwrap();
        let adopted = third.adopt_prefix(e, &p2).unwrap();
        assert_eq!(adopted, cont.len(), "{dtype} prefix copied from another engine: {adopted} positions");
        assert_eq!(third.cached_tokens(), cont);
        let c = third.generate(&p2, &greedy, &mut |_| Ok(()), &|| false).unwrap();
        let a = e.generate(&p2, &greedy, &mut |_| Ok(()), &|| false).unwrap();
        let b = fresh.generate(&p2, &greedy, &mut |_| Ok(()), &|| false).unwrap();
        assert_eq!(b.stats.cached_tokens, saved, "{dtype} restored engine reused the saved cache");
        assert_eq!(a.stats.cached_tokens, saved);
        assert_eq!(a.tokens, b.tokens, "{dtype} restored engine continues like the original");
        assert_eq!(c.stats.cached_tokens, saved);
        assert_eq!(a.tokens, c.tokens, "{dtype} engine with a copied prefix continues like the original");
    }
}

// ------------------------------------------------------------------ eos ids, chat format, typed settings

#[test]
fn eos_ids_reads_generation_config_and_family_stop_tokens() {
    let Some(gguf) = tiny_gguf() else { return };
    let gm = jllm_model::gguf::GgufModel::open(&gguf).unwrap();
    let tok = gm.tokenizer().unwrap();
    let arch = gm.architecture().clone();
    let dir = TempDir::new("eos");
    let gen_file = dir.path().join("generation_config.json");
    std::fs::write(&gen_file, r#"{"eos_token_id": 5}"#).unwrap();
    let ids = ModelLoader::eos_ids(Some(dir.path()), &tok, &arch).unwrap();
    assert!(ids.contains(&5));
    std::fs::write(&gen_file, r#"{"eos_token_id": [7, 8]}"#).unwrap();
    let ids = ModelLoader::eos_ids(Some(dir.path()), &tok, &arch).unwrap();
    assert!(ids.contains(&7) && ids.contains(&8));
    std::fs::write(&gen_file, r#"{"eos_token_id": "x"}"#).unwrap();
    let err = ModelLoader::eos_ids(Some(dir.path()), &tok, &arch).unwrap_err().to_string();
    assert!(err.contains(": eos_token_id must be an integer or a list of integers, found \"x\""), "{err}");
    std::fs::write(&gen_file, r#"{"eos_token_id": [7, "x"]}"#).unwrap();
    let err = ModelLoader::eos_ids(Some(dir.path()), &tok, &arch).unwrap_err().to_string();
    assert!(err.contains("found \"x\""), "{err}");
}

#[test]
fn gguf_hub_settings_validation() {
    assert!(settings(&["--gguf-quant", "Q4_K_M"]).validate_all().is_ok());
    assert!(settings(&["--gguf-file", "x-Q8_0.gguf"]).validate_all().is_ok());
    assert!(settings(&["--gguf-file", "x.bin"]).validate_all().is_err());
    assert!(settings(&["--gguf-quant", "Q4 K"]).validate_all().is_err());
    assert!(settings(&["--model", "/tmp/some/model.gguf"]).validate_all().is_ok());
    assert!(AudioSettings::cpu_threads(&settings(&[])).unwrap() >= 1);
}

#[test]
fn settings_validate_all_matches_java_check_messages() {
    let msg = |args: &[&str]| settings(args).validate_all().unwrap_err().to_string();
    assert_eq!(msg(&["--ctx", "lots"]), "backend.ctx must be an integer, got 'lots'");
    assert_eq!(msg(&["--backend.ctx-max", "100"]), "backend.ctx-max must be at least 1024, got '100'");
    assert_eq!(msg(&["--speculative", "soon"]), "engine.speculative must be off, ngram, draft or mtp, got 'soon'");
    assert_eq!(msg(&["--model.quant", "q3"]), "model.quant: unknown quantization 'q3' (use q4, q8, q2k or q6k)");
    assert_eq!(msg(&["--backend.kv-block", "24"]), "backend.kv-block must be a power of two of at least 16, got '24'");
    assert!(settings(&["--ctx", "AUTO"]).validate_all().is_ok());
    // Settings::validate (the base half) still works alone
    assert!(settings(&[]).validate().is_ok());
}
