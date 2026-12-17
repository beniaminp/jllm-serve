//! Port of `metal/GgufMetalReal.java`: Metal matmul against the dequantized weights on every GGUF-layout tensor of a
//! real file (or a tiny fixture): for each tensor, the single-token (`n = 1`) and tiled-prefill (`n = 9`) kernel are
//! compared with a double-precision product built from `QTensor::dequantize_row`.
//!
//! Usage: `metal-real <model.gguf> [maxTensors]`. Needs the real Metal GPU on macOS (not the emulator), like the Java
//! program; exits 1 when any tensor differs by more than `1e-4` relative to `Σ|w·x|`.
#![forbid(unsafe_code)]

use jllm_formats::codec::RequantizePolicy;
use jllm_formats::gguf::Tensor as GgufTensor;
use jllm_formats::{GgmlType, GgufFile, QTensor, TensorSource};
use jllm_metal::{KernelConfig, Metal, MetalKernels, OpenOptions};
use jllm_model::gguf::GgufWeights;
use std::sync::Arc;

fn canonical(g: &str) -> Option<String> {
    let rest = g.strip_prefix("blk.")?;
    let (layer, suffix) = rest.split_once('.')?;
    if !layer.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let p = format!("model.layers.{layer}.");
    Some(match suffix {
        "attn_q.weight" => p + "self_attn.q_proj.weight",
        "attn_k.weight" => p + "self_attn.k_proj.weight",
        "attn_v.weight" => p + "self_attn.v_proj.weight",
        "attn_output.weight" => p + "self_attn.o_proj.weight",
        "ffn_down.weight" => p + "mlp.down_proj.weight",
        _ => return None,
    })
}

/// Simple LCG + uniform float in [-1, 1), matching the distribution of the Java `Random(3).nextFloat()` test input
/// (the values are a test vector for this harness, not a fixture of Java's exact stream).
struct Rng(u64);
impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((self.0 >> 40) as u32) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

pub fn main(args: &[String]) -> Result<(), (i32, String)> {
    if args.is_empty() {
        return Err((2, "usage: metal-real <model.gguf> [maxTensors]".into()));
    }
    let max = args.get(1).and_then(|s| s.parse::<usize>().ok()).unwrap_or(1000);
    let open = OpenOptions { emulator: Some(false), lib: None };
    if !jllm_metal::metal::available(&open) {
        return Err((1, "Metal is not available".into()));
    }
    let g = Arc::new(GgufFile::open(std::path::Path::new(&args[0])).map_err(|e| (1, e.to_string()))?);
    let policy = RequantizePolicy::from_property(Some("none")).unwrap();
    let src = GgufWeights::new(g.clone(), policy);
    let metal = Metal::create_kernels(&open).map_err(|e| (1, e.to_string()))?;
    let mut k = MetalKernels::new(metal, 1e-6, KernelConfig::default()).map_err(|e| (1, e.to_string()))?;
    let mut bad = 0usize;
    let mut count = 0usize;
    for hf in g.tensors().keys() {
        if count >= max {
            break;
        }
        let name = match hf.as_str() {
            "token_embd.weight" => "model.embed_tokens.weight".to_string(),
            other if other.starts_with("blk.") => match canonical(other) {
                Some(n) => n,
                None => continue,
            },
            _ => continue,
        };
        if !src.has(&name) {
            continue;
        }
        let gt: &GgufTensor = g.tensor(hf).map_err(|e| (1, e.to_string()))?;
        if gt.dims.len() != 2 || matches!(gt.ggml_type, GgmlType::F32 | GgmlType::F16) {
            continue;
        }
        let t: QTensor = src.tensor(&name).map_err(|e| (1, e.to_string()))?;
        let w = k.wrap(t.data()).map_err(|e| (1, e.to_string()))?;
        let cols = t.cols();
        let rows = t.rows();
        let mut row = vec![0f32; cols];
        for n in [1usize, 9] {
            let mut rng = Rng(3);
            let x: Vec<f32> = (0..n * cols).map(|_| rng.next_f32()).collect();
            let inp = k.upload(&x).map_err(|e| (1, e.to_string()))?;
            let out = k.scratch((n * rows * 4) as u64).map_err(|e| (1, e.to_string()))?;
            k.begin().map_err(|e| (1, e.to_string()))?;
            k.matmul(&t, &w, &inp, 0, &out, 0, n as i32, false, None, 0.0, None).map_err(|e| (1, e.to_string()))?;
            k.commit_and_wait().map_err(|e| (1, e.to_string()))?;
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
            count += 1;
            if worst > 1e-4 {
                bad += 1;
                println!(
                    "BAD {:<32} {:?} {}x{} n={}: max error relative to sum|w x| {:.3e}",
                    hf, gt.ggml_type, rows, cols, n, worst
                );
            }
        }
    }
    println!("{count} tensor products compared, {bad} differ");
    if bad > 0 {
        return Err((1, String::new()));
    }
    Ok(())
}
