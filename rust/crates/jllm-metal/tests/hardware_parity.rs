//! X8 hardware parity checks on a real Apple Silicon Metal device (no emulator): dense GGUF formats against the golden
//! fixtures and CPU, the MLA / MoE / Mamba / hybrid / Qwen3-Next backends against the Java-emulator golden greedy ids,
//! and the GGUF block kernels of all formats against double-precision references.
//!
//! Every test prints `SKIP: no Metal GPU ...` and passes on machines without macOS/Metal. `cargo test` on a Mac runs them
//! by default; the emulator suites remain separate (`JLLM_METAL_EMULATOR=1` or `OpenOptions::emulator()`).

mod support;

use jllm_base::json;
use jllm_cpu::cpu_backend::{CpuModel, CpuOptions};
use jllm_formats::codec::RequantizePolicy;
use jllm_formats::{GgmlType, GgufFile, QTensor, QType, TensorSource};
use jllm_kv::KvDtype;
use jllm_metal::backend::MetalOptions;
use jllm_metal::tuner::{Force, TunerConfig};
use jllm_metal::{
    HybridMetalBackend, KernelConfig, MambaMetalBackend, Metal, MetalBackend, MetalKernels, MoeSplit, OpenOptions,
    Qwen3NextMetalBackend,
};
use jllm_kv::KvSparse;
use jllm_model::backend::Model;
use jllm_model::gguf::{GgufModel, GgufWeights};
use jllm_model::model_weights::ModelWeights;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn gpu() -> Option<OpenOptions> {
    let opts = OpenOptions { emulator: Some(false), lib: None };
    if !jllm_metal::metal::available(&opts) {
        eprintln!("SKIP: no Metal GPU on this machine");
        return None;
    }
    Some(opts)
}

fn tiny_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/golden/tiny")
}

fn family_fixture(name: &str) -> Option<PathBuf> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/model/gguf").join(name);
    if p.is_file() {
        Some(p)
    } else {
        eprintln!("SKIP: {} missing", p.display());
        None
    }
}

fn load_weights(path: &Path) -> (Arc<ModelWeights>, usize) {
    let policy = RequantizePolicy::from_property(Some("none")).unwrap();
    let gm = GgufModel::open_with(path, policy).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let vocab = gm.architecture().core().vocab_size;
    let weights = gm.weights().unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    (Arc::new(weights), vocab)
}

fn argmax(l: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in l.iter().enumerate() {
        if v > l[best] {
            best = i;
        }
    }
    best as u32
}

struct Golden {
    prompt: Vec<u32>,
    generated: Vec<u32>,
    top: Vec<(u32, f32)>,
}

fn read_golden(path: &Path) -> Vec<(String, Golden)> {
    let text = std::fs::read_to_string(path).unwrap();
    let v = json::parse(&text).unwrap();
    let prompts = v.get("prompts").and_then(|p| p.as_object()).unwrap();
    prompts
        .iter()
        .map(|(name, p)| {
            let ids = |key: &str| -> Vec<u32> {
                p.get(key).and_then(|a| a.as_array()).unwrap().iter().map(|x| x.as_i64().unwrap() as u32).collect()
            };
            let top = p
                .get("first_top")
                .and_then(|a| a.as_array())
                .unwrap()
                .iter()
                .map(|e| {
                    (
                        e.get("id").and_then(|x| x.as_i64()).unwrap() as u32,
                        e.get("logit").and_then(|x| x.as_f64()).unwrap() as f32,
                    )
                })
                .collect();
            (name.clone(), Golden { prompt: ids("prompt_ids"), generated: ids("generated_ids"), top })
        })
        .collect()
}

fn generate<M: Model>(model: &M, vocab: usize, prompt: &[u32], n: usize) -> (Vec<f32>, Vec<u32>) {
    let mut slot = model.new_slot().unwrap();
    let mut logits = vec![0f32; vocab];
    let mut pos = 0;
    for chunk in prompt.chunks(model.max_batch()) {
        let last = pos + chunk.len() == prompt.len();
        model.forward(&mut *slot, chunk, pos, if last { Some(&mut logits[..]) } else { None }).unwrap();
        pos += chunk.len();
    }
    let first = logits.clone();
    let mut out = vec![argmax(&logits)];
    for _ in 1..n {
        model.forward(&mut *slot, &[*out.last().unwrap()], pos, Some(&mut logits[..])).unwrap();
        pos += 1;
        out.push(argmax(&logits));
    }
    (first, out)
}

fn metal_options(open: &OpenOptions, dir: &Path, ctx: usize, max_batch: usize, kv: KvDtype) -> MetalOptions {
    let mut o = MetalOptions::new(ctx, max_batch, kv);
    o.open = open.clone();
    o.tuner_cache = Some(dir.join("metal-tuning.properties"));
    o
}

#[test]
fn hardware_dense_tiny_matches_golden_and_cpu() {
    let Some(open) = gpu() else { return };
    let dir = tempfile::Builder::new().prefix("jllm-hw-dense-").tempdir().unwrap();
    for stem in [
        "tiny-qwen3-q8_0",
        "tiny-qwen3-q4_0",
        "tiny-qwen3-f16",
        "tiny-qwen3-bf16",
        "tiny-qwen3-q4_1",
        "tiny-qwen3-q5_0",
        "tiny-qwen3-q5_1",
    ] {
        let gguf = tiny_dir().join(format!("{stem}.gguf"));
        if !gguf.is_file() {
            eprintln!("SKIP: {} missing", gguf.display());
            continue;
        }
        let golden = read_golden(&tiny_dir().join(format!("{stem}.golden.json")));
        let (weights, vocab) = load_weights(&gguf);
        let model = MetalBackend::new(weights.clone(), metal_options(&open, dir.path(), 64, 40, KvDtype::F32)).unwrap();
        let cpu = CpuModel::new(
            weights.clone(),
            CpuOptions { ctx: 64, max_batch: 40, threads: 4, kv_dtype: KvDtype::F32, int8: false, deterministic: false },
        )
        .unwrap();
        for (name, g) in &golden {
            let (first, ids) = generate(&model, vocab, &g.prompt, 8);
            let (cpu_first, cpu_ids) = generate(&cpu, vocab, &g.prompt, 8);
            let max_diff =
                g.top.iter().map(|(id, b)| (first[*id as usize] - b).abs()).fold(0f32, f32::max);
            assert!(
                max_diff < 0.08,
                "{stem} {name}: first logits max diff vs golden {max_diff} (got {:?}, want {:?})",
                g.top.iter().map(|(id, _)| (id, first[*id as usize])).collect::<Vec<_>>(),
                g.top
            );
            assert_eq!(&ids[..8], &g.generated[..8], "{stem} {name}: greedy ids differ from golden");
            assert_eq!(&ids[..8], &cpu_ids[..8], "{stem} {name}: Metal greedy ids differ from CPU");
            let scale = cpu_first.iter().map(|v| v.abs()).fold(0f32, f32::max);
            let d = first.iter().zip(&cpu_first).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(d <= 1e-3 * scale + 2e-4, "{stem} {name}: Metal vs CPU logits diff {d} (scale {scale})");
            eprintln!("{stem} {name}: max logit diff vs golden {max_diff:.3e}, vs CPU {d:.3e}");
        }
    }
}

#[test]
fn hardware_families_match_java_golden() {
    let Some(open) = gpu() else { return };
    let dir = tempfile::Builder::new().prefix("jllm-hw-fam-").tempdir().unwrap();
    let opts = |ctx: usize, batch: usize, kv: KvDtype| metal_options(&open, dir.path(), ctx, batch, kv);

    if let Some(p) = family_fixture("tiny-deepseek_v3.gguf") {
        let (w, vocab) = load_weights(&p);
        let m = MetalBackend::new(w, opts(64, 16, KvDtype::F32)).unwrap();
        let (_, ids) = generate(&m, vocab, &[1, 7, 42], 4);
        eprintln!("hardware deepseek_v3 greedy: {ids:?}");
        assert_eq!(ids, vec![86, 502, 467, 109]);
    }
    if let Some(p) = family_fixture("tiny-mamba.gguf") {
        let (w, vocab) = load_weights(&p);
        let m = MambaMetalBackend::new(w, 64, 16, &open).unwrap();
        let (_, ids) = generate(&m, vocab, &[1, 7, 42], 4);
        eprintln!("hardware mamba greedy: {ids:?}");
        assert_eq!(ids, vec![389, 389, 892, 269]);
    }
    for (file, want) in [
        ("tiny-granite4.gguf", vec![42u32, 42, 42, 42]),
        ("tiny-metal-jamba.gguf", vec![806, 811, 197, 108]),
        ("tiny-nemotronh.gguf", vec![576, 566, 582, 452]),
    ] {
        let Some(p) = family_fixture(file) else { continue };
        let (w, vocab) = load_weights(&p);
        let m = HybridMetalBackend::new(w, 64, 16, &open, KvDtype::F32).unwrap();
        let (_, ids) = generate(&m, vocab, &[1, 7, 42], 4);
        eprintln!("hardware {file} greedy: {ids:?}");
        assert_eq!(ids, want, "hardware {file}");
    }
    for (file, want) in [
        ("tiny-qwen3nextmoe.gguf", vec![92u32, 49, 78, 45]),
        ("tiny-qwen35moe.gguf", vec![92, 49, 78, 45]),
    ] {
        let Some(p) = family_fixture(file) else { continue };
        let (w, vocab) = load_weights(&p);
        let m = Qwen3NextMetalBackend::new(w, 64, 16, &open, KvDtype::F32).unwrap();
        let (_, ids) = generate(&m, vocab, &[1, 7, 42], 4);
        eprintln!("hardware {file} greedy: {ids:?}");
        assert_eq!(ids, want, "hardware {file}");
    }
    if let Some(p) = family_fixture("tiny-metal-qwen35-mtp.gguf") {
        let (w, vocab) = load_weights(&p);
        let m = Qwen3NextMetalBackend::new(w, 64, 16, &open, KvDtype::F32).unwrap();
        let mut slot = m.new_slot().unwrap();
        m.enable_mtp(&mut *slot, true).unwrap();
        let mut logits = vec![0f32; vocab];
        m.forward(&mut *slot, &[1, 7, 42], 0, Some(&mut logits)).unwrap();
        let mut ids = Vec::new();
        let mut head = vec![0f32; vocab];
        let mut pos = 3usize;
        let mut bits = String::new();
        for i in 0..5 {
            let next = argmax(&logits);
            ids.push(next);
            if i + 1 < 5 {
                m.mtp_draft(&mut *slot, next, &mut head).unwrap();
                bits.push(if argmax(&head) == 0 { '?' } else { 'd' });
                m.forward(&mut *slot, &[next], pos, Some(&mut logits)).unwrap();
                pos += 1;
            }
        }
        eprintln!("hardware qwen35-mtp greedy: {ids:?}");
        assert_eq!(ids, vec![24, 24, 55, 85, 35]);
    }
}

#[test]
fn hardware_moe_split_and_caches() {
    let Some(open) = gpu() else { return };
    let dir = tempfile::Builder::new().prefix("jllm-hw-split-").tempdir().unwrap();
    let Some(p) = family_fixture("tiny-deepseek_v3.gguf") else { return };
    let (w, vocab) = load_weights(&p);
    let full = MetalBackend::new(w.clone(), metal_options(&open, dir.path(), 64, 16, KvDtype::F32)).unwrap();
    let mut so = full.new_slot().unwrap();
    let mut base = vec![0f32; vocab];
    full.forward(&mut *so, &[1, 7, 42], 0, Some(&mut base)).unwrap();
    let mut next = vec![0f32; vocab];
    full.forward(&mut *so, &[9], 3, Some(&mut next)).unwrap();
    for kv in [KvDtype::F16, KvDtype::Q8] {
        jllm_kv::dtype::set_q8_rotate(false);
        let m = MetalBackend::new(w.clone(), metal_options(&open, dir.path(), 64, 16, kv)).unwrap();
        let mut slot = m.new_slot().unwrap();
        let mut l = vec![0f32; vocab];
        m.forward(&mut *slot, &[1, 7, 42], 0, Some(&mut l)).unwrap();
        m.forward(&mut *slot, &[9], 3, Some(&mut l)).unwrap();
        let d = next.iter().zip(&l).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("hardware deepseek {kv:?} vs F32 next logits diff {d}");
        assert_eq!(argmax(&next), argmax(&l), "deepseek {kv:?} argmax");
        // F16 is close to F32; the Q8 latent cache is the lossy format Java's checks report as 0.296 on this fixture.
        let limit = if kv == KvDtype::F16 { 3e-2 } else { 3.5e-1 };
        assert!(d < limit, "deepseek {kv:?} diff {d}");
    }
    jllm_kv::dtype::set_q8_rotate(false);
    // MoE with the routed experts of layer 0 on the CPU (one cold expert)
    let mut opts = metal_options(&open, dir.path(), 64, 16, KvDtype::F32);
    opts.split = jllm_metal::MoeSplit::with(
        0,
        4,
        false,
        Some(vec![
            Some(vec![false, false, true, false]),
            Some(vec![false; 4]),
            Some(vec![false; 4]),
            Some(vec![false; 4]),
        ]),
        1,
    );
    let split = MetalBackend::new(w.clone(), opts).unwrap();
    let (_, ids) = generate(&split, vocab, &[1, 7, 42], 4);
    eprintln!("hardware deepseek MoE split greedy: {ids:?}");
    assert_eq!(ids, vec![86, 502, 467, 109]);
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next()).collect()
    }
}

/// Port of `metal/GgufMetalReal.java` over the committed tiny GGUFs: every 2D quantized weight matrix of the file
/// through the `n = 1` (single-token) and `n = 9` (tiled prefill) matmul kernels against a double product from
/// `dequantize_row`, tolerance `1e-4` of `Σ|w·x|`.
#[test]
fn hardware_gguf_metal_real_tiny() {
    let Some(open) = gpu() else { return };
    let m = match Metal::create_kernels(&open) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("SKIP: Metal GPU unavailable: {e}");
            return;
        }
    };
    let mut k = MetalKernels::new(m, 1e-6, KernelConfig::default()).unwrap();
    for stem in [
        "tiny-qwen3-q8_0",
        "tiny-qwen3-q4_0",
        "tiny-qwen3-f16",
        "tiny-qwen3-bf16",
        "tiny-qwen3-q4_1",
        "tiny-qwen3-q5_0",
        "tiny-qwen3-q5_1",
    ] {
        let path = tiny_dir().join(format!("{stem}.gguf"));
        if !path.is_file() {
            continue;
        }
        let policy = RequantizePolicy::from_property(Some("none")).unwrap();
        let g = Arc::new(GgufFile::open(&path).unwrap());
        let src = GgufWeights::new(g.clone(), policy);
        let mut count = 0usize;
        for hf in g.tensors().keys() {
            let name = match hf.as_str() {
                "token_embd.weight" => "model.embed_tokens.weight".to_string(),
                other => match other.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
                    Some((l, suffix)) => {
                        let p = format!("model.layers.{l}.");
                        match suffix {
                            "attn_q.weight" => p + "self_attn.q_proj.weight",
                            "attn_k.weight" => p + "self_attn.k_proj.weight",
                            "attn_v.weight" => p + "self_attn.v_proj.weight",
                            "attn_output.weight" => p + "self_attn.o_proj.weight",
                            "ffn_down.weight" => p + "mlp.down_proj.weight",
                            _ => continue,
                        }
                    }
                    None => continue,
                },
            };
            if !src.has(&name) {
                continue;
            }
            let gt = g.tensor(hf).unwrap();
            if gt.dims.len() != 2 || matches!(gt.ggml_type, GgmlType::F32 | GgmlType::F16) {
                continue;
            }
            let t: QTensor = src.tensor(&name).unwrap();
            let w = k.wrap(t.data()).unwrap();
            let (rows, cols) = (t.rows(), t.cols());
            let mut row = vec![0f32; cols];
            for n in [1usize, 9] {
                let x: Vec<f32> = (0..n * cols).map(|i| ((i * 37 % 97) as f32 / 97.0) * 2.0 - 1.0).collect();
                let inp = k.upload(&x).unwrap();
                let out = k.scratch((n * rows * 4) as u64).unwrap();
                k.begin().unwrap();
                k.matmul(&t, &w, &inp, 0, &out, 0, n as i32, false, None, 0.0, None).unwrap();
                k.commit_and_wait().unwrap();
                let got = out.read_f32(0, n * rows);
                let mut worst = 0f64;
                for rr in 0..rows.min(64) {
                    t.dequantize_row(rr, &mut row);
                    for tok in 0..n {
                        let mut want = 0f64;
                        let mut mag = 0f64;
                        for c in 0..cols {
                            let p = row[c] as f64 * x[tok * cols + c] as f64;
                            want += p;
                            mag += p.abs();
                        }
                        worst = worst.max((got[tok * rows + rr] as f64 - want).abs() / (mag + 1e-9));
                    }
                }
                assert!(worst <= 1e-4, "{stem} {hf} n={n}: relative error {worst:.3e}");
                count += 1;
            }
        }
        if count == 0 {
            eprintln!("{stem}: skipped (no tensors with ggml type id >= 2, as in GgufMetalReal)");
        } else {
            eprintln!("{stem}: {count} tensor products compared on hardware");
        }
    }
}

#[test]
fn hardware_kernels_q8_q4_paths() {
    let Some(open) = gpu() else { return };
    let m = match Metal::create_kernels(&open) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("SKIP: Metal GPU unavailable: {e}");
            return;
        }
    };
    let mut k = MetalKernels::new(m, 1e-6, KernelConfig::default()).unwrap();
    let mut rng = Rng(7);
    let (rows, cols) = (40usize, 128usize);
    for t in [QType::Q8_0, QType::Q4_0] {
        let data: Vec<f32> = rng.vec(rows * cols);
        let w = QTensor::quantize(t, rows, cols, &move |r, out| out.copy_from_slice(&data[r * cols..(r + 1) * cols])).unwrap();
        let d: Vec<Vec<f32>> = (0..rows)
            .map(|r| {
                let mut v = vec![0f32; cols];
                w.dequantize_row(r, &mut v);
                v
            })
            .collect();
        let wb = k.wrap(w.data()).unwrap();
        for n in [1usize, 3, 9, 33] {
            let x = rng.vec(n * cols);
            let (xb, ob) = (k.upload(&x).unwrap(), k.scratch((n * rows * 4) as u64).unwrap());
            k.begin().unwrap();
            k.matmul(&w, &wb, &xb, 0, &ob, 0, n as i32, false, None, 0.0, None).unwrap();
            k.commit_and_wait().unwrap();
            let got = ob.read_f32(0, n * rows);
            let mut worst = 0f32;
            for tok in 0..n {
                for r in 0..rows {
                    let want: f64 = d[r]
                        .iter()
                        .zip(&x[tok * cols..(tok + 1) * cols])
                        .map(|(a, b)| f64::from(*a) * f64::from(*b))
                        .sum();
                    let e = ((got[tok * rows + r] as f64) - want).abs();
                    worst = worst.max(e as f32);
                }
            }
            assert!(worst < 5e-3, "hardware matmul {t:?} n={n} max abs diff {worst}");
        }
    }
}


// ------------------------------------------------------------------ remaining X3/X4/X6 hardware checks

fn forced_off() -> TunerConfig {
    TunerConfig {
        flash_prefill: Force::Off,
        flash_decode: Force::Off,
        flash_form: Default::default(),
        decode_attention: Force::Off,
        decode_threads: None,
    }
}

fn run_regions_hw<M: Model>(m: &M, prompt: &[u32], chunk: usize, vocab: usize) -> Vec<f32> {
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

#[test]
fn hardware_gemma4_per_layer_and_d512_match_cpu() {
    let Some(open) = gpu() else { return };
    let dir = tempfile::Builder::new().prefix("jllm-hw-gemma4-").tempdir().unwrap();
    let Some(weights) = support::build_weights("tiny-gemma4", Some(0.75)) else { return };
    let vocab = weights.decoder().unwrap().core.vocab_size;
    let prompt: Vec<u32> = (0..11).map(|i| (1 + i * 17) as u32 % vocab as u32).collect();
    let cpu = CpuModel::new(
        weights.clone(),
        CpuOptions { ctx: 128, max_batch: 16, threads: 4, kv_dtype: KvDtype::F32, int8: false, deterministic: false },
    )
    .unwrap();
    let want = run_regions_hw(&cpu, &prompt, 16, vocab);
    let mut o = metal_options(&open, dir.path(), 128, 16, KvDtype::F32);
    o.tuner = forced_off();
    let m = MetalBackend::new(weights.clone(), o).unwrap();
    let got = run_regions_hw(&m, &prompt, 16, vocab);
    let scale = support::max_abs(&want).max(1.0);
    let d = support::max_diff(&want, &got);
    eprintln!("hardware gemma4 per-layer: cpu vs metal {d:.3e} (scale {scale:.3e})");
    assert!(d <= 2e-2 * scale, "hardware gemma4 per-layer diff {d} of {scale}");
    assert_eq!(argmax(&want), argmax(&got));

    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/model/arch/tiny-gemma4.json");
    if !p.is_file() {
        eprintln!("SKIP: {} missing", p.display());
        return;
    }
    let text = std::fs::read_to_string(&p).unwrap()
        .replace("\"head_dim\": 32", "\"head_dim\": 64")
        .replace("\"global_head_dim\": 64", "\"global_head_dim\": 512");
    let arch = jllm_model::Architecture::parse_text(&text).unwrap();
    let vocab = arch.core().vocab_size;
    let weights = support::weights_from_arch(arch, Some(0.75), 0x51a2);
    let prompt: Vec<u32> = (0..5).map(|i| (3 + i * 13) as u32 % vocab as u32).collect();
    let cpu = CpuModel::new(
        weights.clone(),
        CpuOptions { ctx: 128, max_batch: 16, threads: 4, kv_dtype: KvDtype::F32, int8: false, deterministic: false },
    )
    .unwrap();
    let want = run_regions_hw(&cpu, &prompt, 16, vocab);
    let mut o = metal_options(&open, dir.path(), 128, 16, KvDtype::F32);
    o.tuner = forced_off();
    let m = MetalBackend::new(weights, o).unwrap();
    let got = run_regions_hw(&m, &prompt, 16, vocab);
    let scale = support::max_abs(&want).max(1.0);
    let d = support::max_diff(&want, &got);
    eprintln!("hardware gemma4 d512: cpu vs metal {d:.3e} (scale {scale:.3e})");
    assert!(d <= 2e-2 * scale, "hardware gemma4 d512 diff {d} of {scale}");
    assert_eq!(argmax(&want), argmax(&got));
}

#[test]
fn hardware_sparse_decode_matches_cpu() {
    let Some(open) = gpu() else { return };
    let Some(weights) = support::build_weights("tiny-glm4", Some(0.75)) else { return };
    let dec = weights.decoder().unwrap();
    let vocab = dec.core.vocab_size;
    let cfg = KvSparse::new(true, 2, 0, 8, 1).unwrap();
    KvSparse::set(cfg);
    let (ctx, max_batch, block) = (256usize, 16usize, 16usize);
    let pool = MetalBackend::new_kv_pool(&weights, ctx, 4, KvDtype::F32, block, 0, &open, None).unwrap().unwrap();
    let dir = tempfile::Builder::new().prefix("jllm-hw-sparse-").tempdir().unwrap();
    let mut o = metal_options(&open, dir.path(), ctx, max_batch, KvDtype::F32);
    o.pool = Some(pool);
    let model = MetalBackend::new(weights.clone(), o).unwrap();
    let cpool = CpuModel::new_kv_pool(&weights, ctx, 4, KvDtype::F32, block, 0, false).unwrap().unwrap();
    let cpu = CpuModel::new_with_pool(
        weights.clone(),
        CpuOptions { ctx, max_batch, threads: 4, kv_dtype: KvDtype::F32, int8: false, deterministic: false },
        Some(cpool),
    )
    .unwrap();
    let prompt: Vec<u32> = (0..63).map(|i| ((i * 37 + 11) % vocab) as u32).collect();
    let mut mslot = model.new_slot().unwrap();
    let mut mlog = vec![0f32; vocab];
    for (i, chunk) in prompt.chunks(max_batch).enumerate() {
        let pos = i * max_batch;
        let last = pos + chunk.len() == prompt.len();
        model.forward(&mut *mslot, chunk, pos, last.then_some(&mut mlog[..])).unwrap();
    }
    let msel = model.last_sparse_selection(&*mslot).expect("sparse selection");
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
    eprintln!("hardware sparse selection Metal {msel:?} CPU {csel_i:?}");
    assert_eq!(msel, csel_i);
    let scale = support::max_abs(&clog).max(1.0);
    let d = support::max_diff(&clog, &mlog);
    eprintln!("hardware sparse logits CPU vs Metal {d:.3e} (scale {scale:.3e})");
    assert!(d <= 2e-2 * scale, "hardware sparse diff {d} of {scale}");
    assert_eq!(argmax(&clog), argmax(&mlog));
    KvSparse::set(KvSparse::OFF);
}

#[test]
fn hardware_rebalance_and_memory_plan_run() {
    let Some(open) = gpu() else { return };
    let Some(weights) = support::build_weights("tiny-qwen3moeall", Some(0.75)) else { return };
    let dir = tempfile::Builder::new().prefix("jllm-hw-plan-").tempdir().unwrap();
    let vocab = weights.decoder().unwrap().core.vocab_size;
    let mut o = metal_options(&open, dir.path(), 128, 16, KvDtype::F32);
    o.tuner = forced_off();
    o.split = MoeSplit::with(jllm_metal::moe_split::AUTO, 2, false, None, 1);
    o.expert_stats_dir = Some(dir.path().join("stats"));
    // A large working set keeps the initial plan all-GPU regardless of other hardware tests in this process; the tier
    // with the planner on still allocates the GPU counters so re-placement can be exercised later.
    o.working_set_gb = Some(1.0);
    o.tier = Some(jllm_kv::KvTierConfig::new(0, 0, None, false, true, Some(jllm_kv::Stream::Auto), None).unwrap());
    let m = MetalBackend::new(weights, o).unwrap();
    let mut slot = m.new_slot().unwrap();
    let prompt = [3u32, 9, 27, 81];
    let mut base = vec![0f32; vocab];
    m.forward(&mut *slot, &prompt, 0, Some(&mut base)).unwrap();
    for i in 0..12 {
        m.forward(&mut *slot, &[((i * 7 + 3) % vocab) as u32], 4 + i, None).unwrap();
    }
    let rep = m.memory_report(&*slot).unwrap();
    assert_eq!(rep.get("plan").and_then(|p| p.get("enabled")).and_then(|v| v.as_bool()), Some(true));
    // move two layers' experts to the CPU directly (Java replaceExperts), then rebalance from the usage statistics
    let next = vec![
        Some(vec![true, false, false, false, false, false, false, false]),
        Some(vec![true, true, true, true, true, true, true, true]),
        Some(vec![false; 8]),
        Some(vec![false; 8]),
    ];
    let changed = m.replace_experts(next).unwrap();
    assert_eq!(changed, 2, "two layers moved to the CPU");
    let rep = m.memory_report(&*slot).unwrap();
    assert_eq!(rep.get("experts").and_then(|e| e.get("onCpuExperts")).and_then(|v| v.as_i64()), Some(9));
    assert!(!m.replaying(), "experts on the CPU make decode non-replayable");
    let mut after = vec![0f32; vocab];
    m.forward(&mut *slot, &prompt, 0, Some(&mut after)).unwrap();
    let scale = support::max_abs(&base).max(1.0);
    assert!(support::max_diff(&base, &after) <= 1e-2 * scale, "logits with split experts");
    // with 1 GB of working set the re-planner puts every expert back on the GPU; replay becomes possible
    let moved = m.rebalance_experts();
    eprintln!("hardware rebalance moved {moved} layers");
    assert!(moved > 0, "rebalance moves the split layers back to the GPU");
    assert!(m.replaying(), "all experts on the GPU makes the backend replayable");
    let r0 = m.replayed_steps();
    for _ in 0..2 {
        let mut sl = m.new_slot().unwrap();
        let mut l = vec![0f32; vocab];
        m.forward(&mut *sl, &prompt, 0, Some(&mut l)).unwrap();
        for i in 0..4 {
            m.forward(&mut *sl, &[((i * 11 + 1) % vocab) as u32], 4 + i, Some(&mut l)).unwrap();
        }
    }
    assert!(m.replayed_steps() > r0, "recorded decode steps replay after experts returned to the GPU");
    let rep = m.memory_report(&*slot).unwrap();
    assert_eq!(rep.get("experts").and_then(|e| e.get("onCpuExperts")).and_then(|v| v.as_i64()), Some(0));
}
