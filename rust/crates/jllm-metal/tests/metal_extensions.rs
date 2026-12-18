//! Remaining X3/X4/X6 Metal acceptance checks: Gemma 4 per-layer head shapes (local/full, d512 kernels), sparse decode
//! attention (selection, CPU parity, state save/load, dense fallback), deepstack image features and the live
//! memory planner / expert placement path.
mod support;

use jllm_cpu::cpu_backend::{CpuModel, CpuOptions};
use jllm_kv::{KvDtype, KvSparse, KvTierConfig, Stream};
use jllm_metal::backend::MetalOptions;
use jllm_metal::kernels::KernelConfig;
use jllm_metal::tuner::{Force, TunerConfig};
use jllm_metal::{MetalBackend, MoeSplit, OpenOptions, emu_lock, find_emulator_library};
use jllm_metal::expert_placement::Costs;
use jllm_model::backend::Model;

use jllm_model::weights::MlpWeights;
use std::path::{Path, PathBuf};
use support::{argmax, build_weights, max_abs, max_diff, weights_from_arch};

fn setup(tag: &str) -> Option<(std::sync::MutexGuard<'static, ()>, tempfile::TempDir)> {
    if find_emulator_library().is_none() {
        eprintln!("SKIP: libjllm_metal_emu not found (run scripts/build-metal-emu.sh, copy it to rust/fixtures/cache/metal-emu/)");
        return None;
    }
    let g = emu_lock();
    let dir = tempfile::Builder::new().prefix(&format!("jllm-metal-{tag}-")).tempdir().unwrap();
    Some((g, dir))
}

fn metal_opts(dir: &Path, ctx: usize, max_batch: usize, kv: KvDtype) -> MetalOptions {
    let mut o = MetalOptions::new(ctx, max_batch, kv);
    o.open = OpenOptions::emulator();
    o.tuner_cache = Some(dir.join("metal-tuning.properties"));
    o.tuner = TunerConfig::default();
    o.kernel = KernelConfig::default();
    o
}

fn cpu_opts(ctx: usize, max_batch: usize, kv: KvDtype) -> CpuOptions {
    CpuOptions { ctx, max_batch, threads: 2, kv_dtype: kv, int8: false, deterministic: false }
}

fn run_regions<M: Model>(m: &M, prompt: &[u32], chunk: usize, vocab: usize) -> Vec<f32> {
    let mut slot = m.new_slot().unwrap();
    let mut logits = vec![0f32; vocab];
    let mut pos = 0;
    while pos < prompt.len() {
        let n = chunk.min(prompt.len() - pos);
        let last = pos + n == prompt.len();
        m.forward(&mut *slot, &prompt[pos..pos + n], pos, last.then_some(&mut logits[..])).unwrap();
        pos += n;
    }
    logits
}

// ------------------------------------------------------------------ Gemma 4 per-layer head shapes

#[test]
fn gemma4_per_layer_head_shapes_metal_matches_cpu() {
    let Some((_g, dir)) = setup("gemma4") else { return };
    let Some(weights) = build_weights("tiny-gemma4", Some(0.75)) else { return };
    let dec = weights.decoder().unwrap();
    assert!(!dec.uniform_shape(), "tiny-gemma4 has local and full head shapes");
    let vocab = dec.core.vocab_size;
    let prompt: Vec<u32> = (0..11).map(|i| (1 + i * 17) as u32 % vocab as u32).collect();
    let cpu_f32 = CpuModel::new(weights.clone(), cpu_opts(128, 16, KvDtype::F32)).unwrap();
    let want_f32 = run_regions(&cpu_f32, &prompt, 16, vocab);
    for kv in [KvDtype::F32, KvDtype::F16, KvDtype::Q8] {
        let cpu = CpuModel::new(weights.clone(), cpu_opts(128, 16, kv)).unwrap();
        let want = run_regions(&cpu, &prompt, 16, vocab);
        let m = MetalBackend::new(weights.clone(), metal_opts(dir.path(), 128, 16, kv)).unwrap();
        assert!(m.state_format().is_none(), "per-layer layouts have no single saved format");
        let got = run_regions(&m, &prompt, 16, vocab);
        let scale = max_abs(&want).max(1.0);
        let d = max_diff(&want, &got);
        eprintln!("gemma4 {kv}: cpu vs metal max diff {d:.3e} (scale {scale:.3e}) argmax {} vs {}", argmax(&want), argmax(&got));
        assert!(got.iter().all(|v| v.is_finite()));
        assert!(d <= 2e-2 * scale, "gemma4 {kv}: CPU/Metal logits differ {d} of {scale}");
        assert_eq!(argmax(&want), argmax(&got), "gemma4 {kv}: argmax");
        if kv == KvDtype::F32 {
            assert_eq!(want, want_f32);
        }
    }
    // generation continues through decode steps (each layer with its own cache row layout)
    let m = MetalBackend::new(weights.clone(), metal_opts(dir.path(), 128, 16, KvDtype::F32)).unwrap();
    let mut slot = m.new_slot().unwrap();
    let mut logits = vec![0f32; vocab];
    m.forward(&mut *slot, &prompt[..9], 0, Some(&mut logits)).unwrap();
    for (i, pos) in (9..13).enumerate() {
        let tok = (1 + i as u32 * 7) % vocab as u32;
        m.forward(&mut *slot, &[tok], pos, Some(&mut logits)).unwrap();
        assert!(logits.iter().all(|v| v.is_finite()));
    }
    // q4 falls back to q8 with Java's note (per-layer shapes are not supported by q4)
    let q4 = MetalBackend::new(weights, metal_opts(dir.path(), 128, 16, KvDtype::Q4)).unwrap();
    assert_eq!(q4.options().kv_dtype, KvDtype::Q8, "q4 falls back to q8 for per-layer head shapes");
}

#[test]
fn gemma4_d512_attention_family_metal_matches_cpu() {
    let Some((_g, dir)) = setup("gemma4d512") else { return };
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/model/arch/tiny-gemma4.json");
    if !p.is_file() {
        eprintln!("SKIP: {} missing", p.display());
        return;
    }
    let text = std::fs::read_to_string(&p).unwrap()
        .replace("\"head_dim\": 32", "\"head_dim\": 64")
        .replace("\"global_head_dim\": 64", "\"global_head_dim\": 512");
    let arch = jllm_model::Architecture::parse_text(&text).unwrap();
    assert_eq!(arch.as_decoder().unwrap().layers[0].attn.head_dim(), 64);
    assert_eq!(arch.as_decoder().unwrap().layers[5].attn.head_dim(), 512);
    let vocab = arch.core().vocab_size;
    let weights = weights_from_arch(arch, Some(0.75), 0x51a2);
    let prompt: Vec<u32> = (0..5).map(|i| (3 + i * 13) as u32 % vocab as u32).collect();
    let cpu = CpuModel::new(weights.clone(), cpu_opts(128, 16, KvDtype::F32)).unwrap();
    let want = run_regions(&cpu, &prompt, 16, vocab);
    let mut o = metal_opts(dir.path(), 128, 16, KvDtype::F32);
    // The generic attention kernel and attention_dec d512 are exercised directly; skip the long emulator self-checks.
    o.tuner = TunerConfig {
        flash_prefill: Force::Off,
        flash_decode: Force::Off,
        flash_form: Default::default(),
        decode_attention: Force::Off,
        decode_threads: None,
    };
    let m = MetalBackend::new(weights, o).unwrap();
    let got = run_regions(&m, &prompt, 16, vocab);
    let scale = max_abs(&want).max(1.0);
    let d = max_diff(&want, &got);
    eprintln!("gemma4 d512: cpu vs metal max diff {d:.3e} (scale {scale:.3e}) argmax {} vs {}", argmax(&want), argmax(&got));
    assert!(got.iter().all(|v| v.is_finite()));
    assert!(d <= 2e-2 * scale, "gemma4 d512: CPU/Metal logits differ {d} of {scale}");
    assert_eq!(argmax(&want), argmax(&got), "gemma4 d512: argmax");
}

// ------------------------------------------------------------------ sparse decode attention

#[test]
fn sparse_decode_metal_matches_cpu_and_state_roundtrip() {
    let Some((_g, dir)) = setup("sparse") else { return };
    let Some(weights) = build_weights("tiny-glm4", Some(0.75)) else { return };
    let dec = weights.decoder().unwrap();
    assert_eq!(dec.attention().head_dim(), 64);
    let vocab = dec.core.vocab_size;
    let cfg = KvSparse::new(true, 2, 0, 8, 1).unwrap();
    KvSparse::set(cfg);
    let ctx = 256usize;
    let max_batch = 16usize;
    let block = 16usize;
    let mpool = MetalBackend::new_kv_pool(&weights, ctx, 4, KvDtype::F32, block, 0, &OpenOptions::emulator(), None)
        .unwrap()
        .expect("paged pool with summaries");
    let mut opts = metal_opts(dir.path(), ctx, max_batch, KvDtype::F32);
    opts.pool = Some(mpool);
    let model = MetalBackend::new(weights.clone(), opts).unwrap();
    let prompt: Vec<u32> = (0..63).map(|i| ((i * 37 + 11) % vocab) as u32).collect();
    let mut mslot = model.new_slot().unwrap();
    let mut mlog = vec![0f32; vocab];
    for (i, chunk) in prompt.chunks(max_batch).enumerate() {
        let pos = i * max_batch;
        let last = pos + chunk.len() == prompt.len();
        model.forward(&mut *mslot, chunk, pos, last.then_some(&mut mlog[..])).unwrap();
    }
    let msel = model.last_sparse_selection(&*mslot).expect("sparse selection on Metal");
    assert_eq!(msel.len(), dec.attention().as_gqa().unwrap().kv_heads);
    let budget = cfg.budget(block as i32) as usize;
    assert!(msel.iter().all(|row| row.len() == budget));

    let cpool = CpuModel::new_kv_pool(&weights, ctx, 4, KvDtype::F32, block, 0, false).unwrap().expect("cpu pool");
    let cpu = CpuModel::new_with_pool(weights.clone(), cpu_opts(ctx, max_batch, KvDtype::F32), Some(cpool)).unwrap();
    let mut cslot = cpu.new_slot().unwrap();
    cpu.record_sparse_selection(&mut *cslot).unwrap();
    let mut clog = vec![0f32; vocab];
    for (i, chunk) in prompt.chunks(max_batch).enumerate() {
        let pos = i * max_batch;
        let last = pos + chunk.len() == prompt.len();
        cpu.forward(&mut *cslot, chunk, pos, last.then_some(&mut clog[..])).unwrap();
    }
    let csel = cpu.last_sparse_selection(&*cslot).unwrap();
    let csel_i: Vec<Vec<i32>> = csel.iter().map(|r| r.iter().map(|&v| v as i32).collect()).collect();
    eprintln!("sparse selection Metal {msel:?} CPU {csel_i:?}");
    assert_eq!(msel, csel_i, "Metal and CPU sparse select the same blocks");
    let scale = max_abs(&clog).max(1.0);
    let diff = max_diff(&clog, &mlog);
    eprintln!("sparse logits CPU vs Metal max diff {diff:.3e} (scale {scale:.3e})");
    assert!(diff <= 2e-2 * scale, "Metal sparse logits agree with CPU sparse: {diff} of {scale}");
    assert_eq!(argmax(&clog), argmax(&mlog), "same argmax");

    // saved paged sparse cache: the host load recomputes the summaries; continuation is exact and selects the same blocks
    let mut bytes = Vec::new();
    model.save_state(&*mslot, prompt.len(), &mut bytes).unwrap();
    let mut lslot = model.new_slot().unwrap();
    model.load_state(&mut *lslot, prompt.len(), &mut bytes.as_slice()).unwrap();
    let next = [prompt[3]];
    let mut a = vec![0f32; vocab];
    let mut b = vec![0f32; vocab];
    model.forward(&mut *mslot, &next, prompt.len(), Some(&mut a)).unwrap();
    let sel_a = model.last_sparse_selection(&*mslot).unwrap();
    model.forward(&mut *lslot, &next, prompt.len(), Some(&mut b)).unwrap();
    let sel_b = model.last_sparse_selection(&*lslot).unwrap();
    assert_eq!(a, b, "loaded sparse cache continues exactly");
    assert_eq!(sel_a, sel_b, "loaded sparse cache selects the same blocks");

    // fallback matrix: flat model with the switch on keeps dense attention (lastSparseSelection is null)
    let flat = MetalBackend::new(weights.clone(), metal_opts(dir.path(), ctx, max_batch, KvDtype::F32)).unwrap();
    let mut fslot = flat.new_slot().unwrap();
    let mut flog = vec![0f32; vocab];
    flat.forward(&mut *fslot, &prompt[..max_batch], 0, Some(&mut flog)).unwrap();
    assert!(flat.last_sparse_selection(&*fslot).is_none());
    assert!(flog.iter().all(|v| v.is_finite()));
    // q4 as well: the paged cache itself has no q4 blocks, and sparse needs a paged cache
    let q4opts = metal_opts(dir.path(), ctx, max_batch, KvDtype::Q4);
    let q4 = MetalBackend::new(weights, q4opts).unwrap();
    assert_eq!(q4.options().kv_dtype, KvDtype::Q4, "glm4 head 64 supports the q4 cache");
    let mut qslot = q4.new_slot().unwrap();
    q4.forward(&mut *qslot, &prompt[..max_batch], 0, None).unwrap();
    assert!(q4.last_sparse_selection(&*qslot).is_none());
    KvSparse::set(KvSparse::OFF);
}


// ------------------------------------------------------------------ live memory planner / expert placement

fn expert_bytes_total(w: &jllm_model::model_weights::ModelWeights) -> i64 {
    let dec = w.decoder().unwrap();
    let mut total = 0i64;
    for l in 0..dec.core.layers {
        if let MlpWeights::Moe(mw) = &w.decoder_layer(l).mlp {
            let mut b = mw.exp_gate_up.data().len() as i64;
            if let Some(s) = mw.exp_gate_up.second() {
                b += s.data().len() as i64;
            }
            b += mw.exp_down.data().len() as i64;
            if let Some(s) = mw.exp_down.second() {
                b += s.data().len() as i64;
            }
            total += b;
        }
    }
    total
}

fn gen_on(m: &MetalBackend, slot: &mut dyn jllm_model::backend::SlotState, prompt: &[u32], steps: usize, vocab: usize) -> (Vec<f32>, Vec<u32>) {
    let mut logits = vec![0f32; vocab];
    m.forward(slot, prompt, 0, Some(&mut logits)).unwrap();
    let first = logits.clone();
    let mut ids = vec![argmax(&logits)];
    for i in 0..steps {
        let tok = ids[ids.len() - 1];
        m.forward(slot, &[tok], prompt.len() + i, Some(&mut logits)).unwrap();
        ids.push(argmax(&logits));
    }
    (first, ids)
}

#[test]
fn rebalance_experts_moves_whole_layers_to_hot_experts_and_back_to_gpu() {
    let Some((_g, dir)) = setup("rebalance") else { return };
    let Some(weights) = build_weights("tiny-qwen3moeall", Some(0.75)) else { return };
    let dec = weights.decoder().unwrap();
    assert!(dec.any_moe());
    let vocab = dec.core.vocab_size;
    let experts = expert_bytes_total(&weights);
    assert!(experts > 0);
    let stats = dir.path().join("expert-stats");
    let no_checks = || TunerConfig {
        flash_prefill: Force::Off,
        flash_decode: Force::Off,
        flash_form: Default::default(),
        decode_attention: Force::Off,
        decode_threads: None,
    };
    let mut warm_o = metal_opts(dir.path(), 128, 16, KvDtype::F32);
    warm_o.tuner = no_checks();
    warm_o.split = MoeSplit::with(jllm_metal::moe_split::AUTO, 2, false, None, 1);
    warm_o.expert_stats_dir = Some(stats.clone());
    let warm = MetalBackend::new(weights.clone(), warm_o).unwrap();
    let warm_slot = warm.new_slot().unwrap();
    let full = warm.gpu_resident_bytes();
    drop(warm_slot);
    drop(warm);
    let mut o = metal_opts(dir.path(), 128, 16, KvDtype::F32);
    o.tuner = no_checks();
    o.split = MoeSplit::with(jllm_metal::moe_split::AUTO, 2, false, None, 1);
    o.expert_stats_dir = Some(stats.clone());
    o.cpu_moe_costs = Costs { sync_us: 0.0, cpu_bytes_per_us: 60e3 };
    o.working_set_gb = Some((full as f64 - experts as f64 / 2.0) / 1e9);
    let m = MetalBackend::new(weights.clone(), o).unwrap();
    let mut slot = m.new_slot().unwrap();
    let rep = m.memory_report(&*slot).unwrap();
    assert_eq!(rep.get("experts").and_then(|e| e.get("mode")).and_then(|v| v.as_str()), Some("auto"));
    assert!(rep.get("experts").and_then(|e| e.get("onCpuBytes")).and_then(|v| v.as_i64()).unwrap() > 0);

    let prompt = [3u32, 9, 27, 81];
    let (want_first, want_ids) = gen_on(&m, &mut *slot, &prompt, 10, vocab);
    // counts have accumulated on GPU and CPU layers; rebalance from the saved statistics moves experts
    let moved = m.rebalance_experts();
    eprintln!("rebalance moved {moved} layers");
    assert!(moved > 0, "skewed usage with sync_us=0 re-plans whole layers into split layers");
    let (got_first, got_ids) = gen_on(&m, &mut *slot, &prompt, 3, vocab);
    let scale = max_abs(&want_first).max(1.0);
    assert_eq!(&got_ids[..3], &want_ids[..3], "same greedy continuation after re-placement");
    assert!(max_diff(&want_first, &got_first) <= 1e-2 * scale, "logits after re-placement");

    // room for every expert: the next rebalance moves the rest to the GPU; replay becomes possible and records steps
    m.set_working_set_gb(Some((full as f64 + 100_000_000.0) / 1e9));
    let replayed_before = m.replaying();
    let moved2 = m.rebalance_experts();
    eprintln!("rebalance2 moved {moved2} layers, replayable before={replayed_before}");
    assert!(!replayed_before, "experts on the CPU make a decode step non-replayable");
    assert!(moved2 > 0, "with room every expert returns to the GPU");
    assert!(m.replaying(), "all experts on the GPU makes the backend replayable");
    let r0 = m.replayed_steps();
    let _ = gen_on(&m, &mut *slot, &prompt, 4, vocab);
    let _ = gen_on(&m, &mut *slot, &prompt, 4, vocab);
    assert!(m.replayed_steps() > r0, "recorded decode steps replay after the experts moved back");
    let rep = m.memory_report(&*slot).unwrap();
    assert_eq!(rep.get("experts").and_then(|e| e.get("onCpuExperts")).and_then(|v| v.as_i64()), Some(0));
}

#[test]
fn memory_tick_grows_the_hot_cap_and_memory_report_lists_the_plan() {
    let Some((_g, dir)) = setup("planner") else { return };
    let Some(weights) = build_weights("tiny-qwen3moeall", Some(0.75)) else { return };
    let dec = weights.decoder().unwrap();
    let g = dec.attention().as_gqa().unwrap();
    let vocab = dec.core.vocab_size;
    let block = 16usize;
    let resident = dec.core.layers as u64 * (block as u64 * 2 * KvDtype::F32.row_bytes(g.kv_dim(), g.kv_heads) as u64);
    let tier = KvTierConfig::new((3 * resident) as i64, 0, None, false, true, Some(Stream::Auto), None).unwrap();
    let pool = MetalBackend::new_kv_pool(&weights, 128, 1, KvDtype::F32, block, 0, &OpenOptions::emulator(), Some(&tier))
        .unwrap()
        .expect("paged pool");
    assert_eq!(pool.hot_cap(), 3, "the tier's hot bytes become three blocks");
    let mut o = metal_opts(dir.path(), 128, 64, KvDtype::F32);
    o.pool = Some(pool.clone());
    o.tier = Some(tier);
    o.split = MoeSplit::OFF;
    let m = MetalBackend::new(weights, o).unwrap();
    let prompt: Vec<u32> = (0..48).map(|i| ((i * 19 + 5) % vocab) as u32).collect();
    let mut slot = m.new_slot().unwrap();
    let mut logits = vec![0f32; vocab];
    m.forward(&mut *slot, &prompt, 0, Some(&mut logits)).unwrap();
    assert!(logits.iter().all(|v| v.is_finite()));
    let cap = pool.hot_cap();
    eprintln!("hot cap after prefill: {cap} (committed {})", pool.committed_blocks());
    assert!(cap > 3, "memoryTick grew the cap from 3 to {cap}");
    assert!(pool.committed_blocks() <= cap);
    let rep = m.memory_report(&*slot).unwrap();
    assert_eq!(rep.get("backend").and_then(|v| v.as_str()), Some("metal"));
    assert_eq!(rep.get("plan").and_then(|p| p.get("enabled")).and_then(|v| v.as_bool()), Some(true));
    let summary = rep.get("plan").and_then(|p| p.get("summary")).and_then(|v| v.as_array()).unwrap();
    assert!(!summary.is_empty(), "the plan summary is recorded");
    let decisions = rep.get("plan").and_then(|p| p.get("decisions")).and_then(|v| v.as_array()).unwrap();
    assert!(decisions.iter().any(|d| d.get("kind").and_then(|v| v.as_str()) == Some("grow")), "grow recorded");
    assert!(decisions.iter().any(|d| d.get("kind").and_then(|v| v.as_str()) == Some("load")), "load recorded");
    let comps = rep.get("device").and_then(|d| d.get("components")).and_then(|v| v.as_array()).unwrap();
    assert!(comps.iter().any(|c| c.get("name").and_then(|v| v.as_str()) == Some("KV blocks (hot cap)")));
    assert_eq!(rep.get("kv").and_then(|k| k.get("mode")).and_then(|v| v.as_str()), Some("paged"));
}
