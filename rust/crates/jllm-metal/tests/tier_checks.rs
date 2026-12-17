//! Port of the Metal checks of `TierChecks.java` (work package X6): paged pool with a hot cap of five blocks in front of a
//! two-block host tier and block files, and adoption back with the flat cache's logits, bit for bit; q8 rotated keys too.
//! Skipped with a message when the emulator library is absent.

use jllm_formats::codec::RequantizePolicy;
use jllm_kv::tier::attach;
use jllm_kv::{KvDtype, KvPool, KvTierConfig, Stream as KvStream};
use jllm_metal::backend::MetalOptions;
use jllm_metal::{MetalBackend, OpenOptions, emu_lock, find_emulator_library};
use jllm_model::backend::Model;
use jllm_model::gguf::GgufModel;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const CTX: usize = 128;
const BATCH: usize = 64;

fn tiny_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/golden/tiny")
}

fn load() -> Option<Arc<jllm_model::model_weights::ModelWeights>> {
    let gguf = tiny_dir().join("tiny-qwen3-q8_0.gguf");
    if !gguf.is_file() {
        eprintln!("SKIP: {} missing", gguf.display());
        return None;
    }
    let policy = RequantizePolicy::from_property(Some("none")).unwrap();
    let gm = GgufModel::open_with(&gguf, policy).unwrap();
    Some(Arc::new(gm.weights().unwrap()))
}

struct Ctx {
    dir: tempfile::TempDir,
    tuner: PathBuf,
}

fn opts(c: &Ctx, kv: KvDtype, pool: Option<Arc<KvPool>>) -> MetalOptions {
    let mut o = MetalOptions::new(CTX, BATCH, kv);
    o.open = OpenOptions::emulator();
    o.tuner_cache = Some(c.tuner.clone());
    o.pool = pool;
    o
}

fn step(model: &MetalBackend, slot: &mut dyn jllm_model::backend::SlotState, tokens: &[u32], pos: usize, n: usize, all: bool, vocab: usize) -> Vec<f32> {
    if all {
        let mut out = vec![0f32; n * vocab];
        model.forward_all(slot, &tokens[pos..pos + n], pos, &mut out, vocab).unwrap();
        out
    } else {
        let mut out = vec![0f32; vocab];
        model.forward(slot, &tokens[pos..pos + n], pos, Some(&mut out)).unwrap();
        out
    }
}

#[test]
fn pool_tiers_metal() {
    if find_emulator_library().is_none() {
        eprintln!("SKIP: libjllm_metal_emu not found (run scripts/build-metal-emu.sh, copy it to rust/fixtures/cache/metal-emu/)");
        return;
    }
    let _g = emu_lock();
    let Some(w) = load() else { return };
    let vocab = w.arch.core().vocab_size;
    let dir = tempfile::Builder::new().prefix("jllm-tier-").tempdir().unwrap();
    let ctx = Ctx { tuner: dir.path().join("metal-tuning.properties"), dir };
    let tokens: Vec<u32> = (0..CTX).map(|i| ((i * 37 + 11) % vocab.min(600)) as u32).collect();
    let tokens_i: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
    let open = OpenOptions::emulator();
    for (dt, rot) in [(KvDtype::F32, false), (KvDtype::F16, false), (KvDtype::Q8, false), (KvDtype::Q8, true)] {
        jllm_kv::dtype::set_q8_rotate(rot);
        let cfg = |hot: i64, host: i64, dir: &Path| {
            KvTierConfig::new(hot, host, None, true, false, Some(KvStream::Off), Some(dir.to_path_buf())).unwrap()
        };
        let pool = MetalBackend::new_kv_pool(&w, CTX, 1, dt, 16, 0, &open, Some(&cfg(0, 0, dir_path(&ctx.dir)))).unwrap().unwrap();
        pool.set_hot_cap(5);
        let block_bytes = pool.storage().spill_bytes() as i64;
        let files = tempfile::Builder::new().prefix("blocks-").tempdir_in(dir_path(&ctx.dir)).unwrap();
        let t = attach(&pool, &cfg(0, 2 * block_bytes, dir_path(&ctx.dir)), &format!("arch-smoke metal {dt} {rot}"), files.path(), 1 << 30).unwrap();
        let flat = MetalBackend::new(w.clone(), opts(&ctx, dt, None)).unwrap();
        let mut fa = flat.new_slot().unwrap();
        {
            let paged = MetalBackend::new(w.clone(), opts(&ctx, dt, Some(pool.clone()))).unwrap();
            let mut a = paged.new_slot().unwrap();
            step(&paged, &mut *a, &tokens, 0, 20, false, vocab);
            step(&paged, &mut *a, &tokens, 20, 28, false, vocab);
            a.kv_sequence_mut().unwrap().as_paged_mut().unwrap().publish(&tokens_i, 48);
        }
        step(&flat, &mut *fa, &tokens, 0, 20, false, vocab);
        step(&flat, &mut *fa, &tokens, 20, 28, false, vocab);
        for k in 1..=3usize {
            let pk: Vec<u32> = (0..CTX).map(|i| ((tokens[i] as usize * (k + 2) + 17 * k) % vocab.min(600)) as u32).collect();
            let pki: Vec<i32> = pk.iter().map(|&x| x as i32).collect();
            let paged = MetalBackend::new(w.clone(), opts(&ctx, dt, Some(pool.clone()))).unwrap();
            let mut d = paged.new_slot().unwrap();
            for pos in [0usize, 16, 32] {
                step(&paged, &mut *d, &pk, pos, 16, false, vocab);
            }
            d.kv_sequence_mut().unwrap().as_paged_mut().unwrap().publish(&pki, 48);
        }
        t.drain();
        let s = pool.stats();
        assert!(s.committed_blocks <= 5, "{dt} rot {rot}: {} committed blocks (hot cap 5)", s.committed_blocks);
        assert!(s.evictions > 0, "{dt} rot {rot}: no evictions");
        assert!(t.stats().demotions > 0, "{dt} rot {rot}: no demotions to files");
        let paged = MetalBackend::new(w.clone(), opts(&ctx, dt, Some(pool.clone()))).unwrap();
        let mut b = paged.new_slot().unwrap();
        let found = b.kv_sequence_mut().unwrap().as_paged_mut().unwrap().match_prefix(&tokens_i, 47);
        t.drain();
        let got = b.kv_sequence_mut().unwrap().as_paged_mut().unwrap().adopt(&tokens_i, found);
        let lb = step(&paged, &mut *b, &tokens, 32, 16, false, vocab);
        let lf = step(&flat, &mut *fa, &tokens, 32, 16, false, vocab);
        assert_eq!((found, got), (32, 32), "{dt} rot {rot}: adopted prefix");
        assert_eq!(lb, lf, "{dt} rot {rot}: adopted paged logits differ from the flat cache");
        assert!(pool.stats().reloads > 0, "{dt} rot {rot}: no reloads");
    }
    jllm_kv::dtype::set_q8_rotate(false);
}

fn dir_path(d: &tempfile::TempDir) -> &Path {
    d.path()
}
