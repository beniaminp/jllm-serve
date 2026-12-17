//! WP C7 acceptance checks: Mamba, the attention / state-space hybrids (Granite 4, Nemotron-H, Jamba) and Qwen3-Next /
//! Qwen3.5 on the CPU backend. Ported from `Qwen3NextChecks.java` (worked example, real config, reference logits, chunking
//! invariance, saved / loaded / copied state, rollback, embeddings and M-RoPE positions), `GgufQwenNextTest.java` (GGUF
//! fixtures and the multi-token-prediction head), `GgufArchSmoke.java` / `ArchSmoke.java` (the family fixtures), and
//! `SmokeTest.java`'s scan / softplus / conv helper checks. Tiny GGUF fixtures live under `fixtures/model/gguf` and
//! `fixtures/golden/gguf-families`; a missing file skips its case with a message. Golden logits are in `fixtures/golden/c7`.
#![allow(clippy::needless_range_loop)]

use std::sync::Arc;

use jllm_base::json::{self, Value};
use jllm_cpu::cpu_backend::{CpuModel, CpuOptions};
use jllm_cpu::mamba::{conv_step, scan_step, softplus};
use jllm_cpu::qwen3next::recurrent_step;
use jllm_formats::codec::RequantizePolicy;
use jllm_kv::KvDtype;
use jllm_model::backend::Model;
use jllm_model::gguf::GgufModel;
use jllm_model::rope::RopePositions;
use jllm_model::Architecture;

const PROMPT_ARCH: [u32; 12] = [1, 7, 42, 99, 13, 5, 250, 8, 77, 31, 600, 9];
const PROMPT_QWEN: [u32; 12] = [1, 5, 17, 33, 2, 40, 9, 77, 12, 60, 3, 21];
const LONG: usize = 150;

fn fixtures() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

fn fixture_path(name: &str) -> Option<std::path::PathBuf> {
    let root = fixtures();
    let candidates = [
        root.join("model/gguf").join(format!("tiny-{name}.gguf")),
        root.join("golden/gguf-families").join(format!("{name}.gguf")),
    ];
    for p in candidates {
        if p.is_file() {
            return Some(p);
        }
    }
    eprintln!("SKIP: no GGUF fixture for {name}");
    None
}

fn opts(ctx: usize, max_batch: usize, dtype: KvDtype) -> CpuOptions {
    CpuOptions { ctx, max_batch, threads: 2, kv_dtype: dtype, int8: false, deterministic: false }
}

fn load_model(name: &str, o: CpuOptions) -> Option<CpuModel> {
    let path = fixture_path(name)?;
    let policy = RequantizePolicy::from_property(Some("none")).ok()?;
    let gm = GgufModel::open_with(&path, policy).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let weights = gm.weights().unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    Some(CpuModel::new(Arc::new(weights), o).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
}

fn golden(name: &str) -> Option<Value> {
    let p = fixtures().join("golden/c7").join(format!("{name}.json"));
    if !p.is_file() {
        eprintln!("SKIP: {} missing", p.display());
        return None;
    }
    Some(json::parse(&std::fs::read_to_string(&p).unwrap()).unwrap())
}

fn floats(v: &Value) -> Vec<f32> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
}

fn ints(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as u32).collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}

fn max_abs(a: &[f32]) -> f32 {
    a.iter().fold(0f32, |m, v| m.max(v.abs()))
}

fn argmax(a: &[f32]) -> u32 {
    let mut best = 0usize;
    for i in 1..a.len() {
        if a[i] > a[best] {
            best = i;
        }
    }
    best as u32
}

fn bits(a: &[f32]) -> Vec<u32> {
    a.iter().map(|v| v.to_bits()).collect()
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    max_diff(a, b) / max_abs(a).max(1e-12)
}

/// `java.util.Random(seed).nextInt(n)` as `Qwen3NextChecks.longPrompt` uses it.
struct JavaRandom {
    seed: u64,
}

impl JavaRandom {
    fn new(seed: i64) -> JavaRandom {
        JavaRandom { seed: ((seed as u64) ^ 0x5DEECE66D) & ((1u64 << 48) - 1) }
    }
    fn next(&mut self, bits: u32) -> i32 {
        self.seed = (self.seed.wrapping_mul(0x5DEECE66D).wrapping_add(0xB)) & ((1u64 << 48) - 1);
        (self.seed >> (48 - bits)) as i32
    }
    fn next_int(&mut self, n: i32) -> i32 {
        if n & (n - 1) == 0 {
            return ((n as i64 * self.next(31) as i64) >> 31) as i32;
        }
        loop {
            let bits = self.next(31);
            let val = bits % n;
            if bits.wrapping_sub(val).wrapping_add(n - 1) >= 0 {
                return val;
            }
        }
    }
}

fn long_prompt(vocab: usize) -> Vec<u32> {
    let mut r = JavaRandom::new(42);
    (0..LONG).map(|_| r.next_int(vocab as i32) as u32).collect()
}

// ------------------------------------------------------------------ helper checked values (SmokeTest)

#[test]
fn scan_step_softplus_and_conv_step_match_java() {
    // SmokeTest.scanSoftplusConv (Java values from the test's comments)
    let a = [-1f32, -2f32];
    let bc = [1.0f32, 2.0, 3.0, 4.0];
    let mut s = [1.0f32, 0.5];
    let y = scan_step(0.5, 2.0, &a, &mut s, &bc, 2);
    let e1 = (-0.5f64).exp() + 1.0;
    let e2 = 0.5 * (-1.0f64).exp() + 2.0;
    assert!((s[0] as f64 - e1).abs() < 1e-6 && (s[1] as f64 - e2).abs() < 1e-6, "{s:?}");
    assert!((s[0] - 1.606_530_7).abs() < 1e-6 && (s[1] - 2.183_939_7).abs() < 1e-6);
    assert!((y - 13.555_351).abs() < 1e-4, "scan step output {y}");
    let mut s1 = [1.0f32, 1.0];
    let y1 = scan_step(1.0, 2.0, &[0.0, -(2f32.ln())], &mut s1, &[0.5, 1.0, 1.0, 2.0], 2);
    assert!((s1[0] - 2.0).abs() < 1e-6 && (s1[1] - 2.5).abs() < 1e-6 && (y1 - 7.0).abs() < 1e-5, "{s1:?} {y1}");
    let y0b = scan_step(0.0, 5.0, &a, &mut s, &bc, 2);
    assert!((y0b - y).abs() < 1e-4 && (s[0] as f64 - e1).abs() < 1e-6, "dt = 0 keeps the state, {y0b}");
    assert!((softplus(0.0) - std::f64::consts::LN_2 as f32).abs() < 1e-6);
    assert_eq!(softplus(25.0), 25.0);
    assert!(softplus(-30.0).abs() < 1e-12);

    // causal conv d_conv = 4, state (1, -1, 2), new input 3, bias 0.5 -> 17.5 then SiLU
    let mut st = [1.0f32, -1.0, 2.0];
    let c1 = conv_step(&[1.0, 2.0, 3.0, 4.0], 0.5, &mut st, 4, 3.0);
    let silu = 17.5f32 / (1.0 + (-17.5f64).exp() as f32);
    assert!((c1 - silu).abs() < 1e-5);
    assert_eq!(st, [-1.0, 2.0, 3.0]);
    let mut st2 = [0.0f32; 3];
    let c2 = conv_step(&[0.0, 0.0, 0.0, 1.0], 0.0, &mut st2, 4, 1.0);
    assert!((c2 - 0.7310586).abs() < 1e-6 && st2 == [0.0, 0.0, 1.0]);
    let mut st3 = [0.0f32; 3];
    let mut outs = [0f32; 4];
    let inp = [1.0f32, 0.0, 0.0, 0.0];
    for t in 0..4 {
        outs[t] = conv_step(&[1.0, 0.0, 0.0, 0.0], 0.0, &mut st3, 4, inp[t]);
    }
    assert!((outs[3] - 0.7310586).abs() < 1e-6 && outs[0] == 0.0 && outs[1] == 0.0 && outs[2] == 0.0);
}

#[test]
fn delta_rule_worked_example_matches_java() {
    let mut s1 = [1.0f32, 0.0];
    let out = recurrent_step(&mut s1, &[0.6, 0.8], &[0.6, 0.8], 2.0, 0.5, 1.0);
    assert!((s1[0] - 1.52).abs() < 1e-6 && (s1[1] - 1.36).abs() < 1e-6 && (out - 2.0).abs() < 1e-6, "{s1:?} {out}");
    let mut s2 = [1.0f32, 0.0];
    let out2 = recurrent_step(&mut s2, &[0.6, 0.8], &[0.6, 0.8], 2.0, 0.5, 0.5);
    assert!((s2[0] - 1.01).abs() < 1e-6 && (s2[1] - 0.68).abs() < 1e-6 && (out2 - 1.15).abs() < 1e-6, "{s2:?} {out2}");
}

// ------------------------------------------------------------------ architecture config (Qwen3NextChecks.realConfig)

#[test]
fn qwen3next_real_config_shapes() {
    let text = r#"{"architectures": ["Qwen3NextForCausalLM"], "bos_token_id": 151643, "decoder_sparse_step": 1,
         "eos_token_id": 151645, "full_attention_interval": 4, "head_dim": 256, "hidden_act": "silu",
         "hidden_size": 2048, "intermediate_size": 5120, "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
         "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_value_head_dim": 128,
         "max_position_embeddings": 262144, "mlp_only_layers": [], "model_type": "qwen3_next",
         "moe_intermediate_size": 512, "norm_topk_prob": true, "num_attention_heads": 16, "num_experts": 512,
         "num_experts_per_tok": 10, "num_hidden_layers": 48, "num_key_value_heads": 2, "partial_rotary_factor": 0.25,
         "rms_norm_eps": 1e-06, "rope_scaling": null, "rope_theta": 10000000, "shared_expert_intermediate_size": 512,
         "tie_word_embeddings": false, "torch_dtype": "bfloat16", "use_sliding_window": false, "vocab_size": 151936}"#;
    let Architecture::Qwen3Next(a) = Architecture::parse_text(text).unwrap() else { panic!("not Qwen3Next") };
    let d = &a.delta_net;
    assert_eq!(a.full_layers(), 12);
    assert_eq!(a.linear_layers(), 36);
    assert!(a.is_full(3) && a.is_full(47) && !a.is_full(4));
    assert_eq!(a.kind_index(47), 11);
    assert_eq!(a.kind_index(46), 35);
    assert_eq!(a.rope.rotary_dim, 64);
    assert_eq!(a.attention.kv_dim(), 512);
    assert_eq!(a.attention.q_dim(), 4096);
    assert_eq!(d.conv_dim(), 8192);
    assert_eq!(d.proj_dim(), 12352);
    assert_eq!(d.state_size() * 4, 2 * 1024 * 1024);
    assert_eq!(d.conv_state_size(), 8192 * 3);
    assert_eq!(a.max_experts(), 512);
    assert_eq!(a.max_top_k(), 10);
    assert_eq!(a.max_mlp_dim(), 512);
    assert!(a.mlps.iter().all(|m| matches!(m, jllm_model::mlp::Mlp::Moe(_))));
    assert_eq!(a.core.eos_token_ids, vec![151645]);
}

// ------------------------------------------------------------------ golden logits & greedy tokens for every fixture family

fn check_golden(name: &str) {
    let Some(g) = golden(name) else { return };
    let Some(model) = load_model(name, opts(64, 16, KvDtype::F32)) else { return };
    let prompt = ints(g.get("prompt").unwrap());
    let expect = floats(g.get("logits").unwrap());
    let greedy = ints(g.get("greedy").unwrap());
    let vocab = model.weights().arch.core().vocab_size;
    assert_eq!(expect.len(), vocab);
    let mut slot = model.new_slot().unwrap();
    let mut logits = vec![0f32; vocab];
    model.forward(&mut *slot, &prompt, 0, Some(&mut logits)).unwrap();
    let rel = rel(&expect, &logits);
    assert!(rel <= 1e-3, "{name}: logits vs Java max|ref-engine| / max|ref| = {rel:e}");
    let mut got = vec![argmax(&logits)];
    for i in 1..greedy.len() {
        model.forward(&mut *slot, &[got[got.len() - 1]], prompt.len() + i - 1, Some(&mut logits)).unwrap();
        got.push(argmax(&logits));
    }
    assert_eq!(got, greedy, "{name}: greedy tokens vs Java");
    let sf = match g.get("stateFormat") {
        Some(Value::Str(s)) => Some(s.as_str()),
        _ => None,
    };
    assert_eq!(model.state_format().as_deref(), sf, "{name}: state format");
    assert!(!model.supports_prefix_reuse(), "{name}: a recurrent state cannot be rewound");
    if matches!(model.weights().arch, Architecture::Mamba(_) | Architecture::Hybrid(_)) {
        assert!(!model.supports_rollback());
        assert!(model.state_format().is_none());
        let mut buf = Vec::new();
        assert!(model.save_state(&*slot, prompt.len(), &mut buf).is_err(), "{name}: no saved state for a recurrent-only model");
    }
    eprintln!("{name}: golden logits rel {rel:e}, greedy {got:?}");
}

#[test]
fn qwen3next_and_qwen35_golden_logits() {
    for name in ["qwen3nextmoe", "qwen35moe", "qwen35-mtp"] {
        check_golden(name);
    }
}

#[test]
fn mamba_and_hybrid_golden_logits() {
    for name in ["mamba", "mamba3", "granite", "nemotron-h", "jamba"] {
        check_golden(name);
    }
}

// ------------------------------------------------------------------ chunking invariance (ArchSmoke Mamba/hybrids, Qwen3NextChecks)

fn check_chunked(name: &str, prompt: &[u32], chunks: &[usize], vocab: usize) {
    let Some(model) = load_model(name, opts(256, LONG, KvDtype::F32)) else { return };
    let mut expect = vec![0f32; vocab];
    {
        let mut slot = model.new_slot().unwrap();
        model.forward(&mut *slot, prompt, 0, Some(&mut expect)).unwrap();
    }
    let scale = max_abs(&expect).max(1e-12);
    // whole prompt in one call, chunks of each size, token by token
    let mut slot = model.new_slot().unwrap();
    let mut whole = vec![0f32; vocab];
    model.forward(&mut *slot, prompt, 0, Some(&mut whole)).unwrap();
    assert_eq!(bits(&expect), bits(&whole), "{name}: state reset at position 0 gives the same logits");
    for &ch in chunks {
        let mut slot = model.new_slot().unwrap();
        let mut pos = 0;
        let mut logits = vec![0f32; vocab];
        while pos < prompt.len() {
            let n = ch.min(prompt.len() - pos);
            let last = pos + n == prompt.len();
            model.forward(&mut *slot, &prompt[pos..pos + n], pos, last.then_some(&mut logits[..])).unwrap();
            pos += n;
        }
        let d = max_diff(&expect, &logits) / scale;
        assert!(d <= 1e-4, "{name}: chunks of {ch} vs one call differ {d:e}");
    }
    let mut slot = model.new_slot().unwrap();
    let mut logits = vec![0f32; vocab];
    for (i, &tok) in prompt.iter().enumerate() {
        let last = i + 1 == prompt.len();
        model.forward(&mut *slot, &[tok], i, last.then_some(&mut logits[..])).unwrap();
    }
    let d = max_diff(&expect, &logits) / scale;
    assert!(d <= 1e-4, "{name}: token by token vs one call differ {d:e}");
}

#[test]
fn mamba_and_hybrids_chunk_invariance_and_state_errors() {
    let prompt = PROMPT_ARCH;
    for (name, vocab) in [("mamba", 1000usize), ("mamba3", 1000), ("granite", 1000), ("nemotron-h", 1000), ("jamba", 1000)] {
        check_chunked(name, &prompt, &[5, 7], vocab);
    }
    // wrong continuation position is refused; pos 0 starts a new sequence
    let Some(model) = load_model("jamba", opts(64, 16, KvDtype::F32)) else { return };
    let mut slot = model.new_slot().unwrap();
    model.forward(&mut *slot, &[1, 2, 3], 0, None).unwrap();
    let e = model.forward(&mut *slot, &[4], 5, None).unwrap_err().to_string();
    assert!(e.contains("the hybrid state holds 3 tokens, cannot continue at 5"), "{e}");
    model.forward(&mut *slot, &[4], 3, None).unwrap();
    model.forward(&mut *slot, &[5], 0, None).unwrap(); // restart
    let Some(model) = load_model("mamba", opts(64, 16, KvDtype::F32)) else { return };
    let mut slot = model.new_slot().unwrap();
    model.forward(&mut *slot, &[1, 2, 3], 0, None).unwrap();
    let e = model.forward(&mut *slot, &[4], 4, None).unwrap_err().to_string();
    assert!(e.contains("Mamba state holds 3 tokens, cannot continue at 4"), "{e}");
    assert!(model.forward(&mut *slot, &[4], 3, None).is_ok());
    // context / batch validation message
    let e = model.forward(&mut *slot, &[1], 64, None).unwrap_err().to_string();
    assert!(e.contains("bad forward(n=1, pos=64)"), "{e}");
}

#[test]
fn hybrid_forward_all_matches_single_token_rows() {
    let Some(model) = load_model("granite", opts(64, 16, KvDtype::F32)) else { return };
    let vocab = model.weights().arch.core().vocab_size;
    let prompt = PROMPT_ARCH;
    let mut slot = model.new_slot().unwrap();
    let mut rows = vec![0f32; prompt.len() * vocab];
    model.forward_all(&mut *slot, &prompt, 0, &mut rows, vocab).unwrap();
    let mut slot2 = model.new_slot().unwrap();
    for (t, &tok) in prompt.iter().enumerate() {
        let mut row = vec![0f32; vocab];
        model.forward(&mut *slot2, &[tok], t, Some(&mut row)).unwrap();
        let d = rel(&rows[t * vocab..(t + 1) * vocab], &row);
        assert!(d <= 1e-4, "forward_all row {t} vs single token differs {d:e}");
    }
}

// ------------------------------------------------------------------ Qwen3-Next: chunking, states, rollback, embeddings, MTP

#[test]
fn qwen3next_chunks_64_7_loop_and_token_by_token_agree() {
    for name in ["qwen3nextmoe", "qwen35moe", "qwen35-mtp"] {
        let Some(g) = golden(name) else { continue };
        let vocab = floats(g.get("logits").unwrap()).len();
        let t = long_prompt(vocab);
        let Some(model) = load_model(name, opts(256, LONG, KvDtype::F32)) else { continue };
        let mut c64 = vec![0f32; vocab];
        let mut c7 = vec![0f32; vocab];
        let mut token_loop = vec![0f32; vocab];
        let mut single = vec![0f32; vocab];
        model.set_recurrence(true, 64);
        let mut slot = model.new_slot().unwrap();
        model.forward(&mut *slot, &t, 0, Some(&mut c64)).unwrap();
        model.set_recurrence(true, 7);
        let mut slot = model.new_slot().unwrap();
        model.forward(&mut *slot, &t, 0, Some(&mut c7)).unwrap();
        model.set_recurrence(false, 1);
        let mut slot = model.new_slot().unwrap();
        model.forward(&mut *slot, &t, 0, Some(&mut token_loop)).unwrap();
        let mut slot = model.new_slot().unwrap();
        for i in 0..LONG {
            model.forward(&mut *slot, &t[i..=i], i, (i + 1 == LONG).then_some(&mut single[..])).unwrap();
        }
        let s = max_abs(&token_loop).max(1e-12);
        let d64 = max_diff(&token_loop, &c64) / s;
        let d7 = max_diff(&token_loop, &c7) / s;
        let d1 = max_diff(&token_loop, &single) / s;
        eprintln!("{name}: chunks 64 {d64:e}, chunks 7 {d7:e}, single tokens {d1:e}");
        assert!(d64 <= 1e-4 && d7 <= 1e-4 && d1 <= 1e-4, "{name}: chunking mismatch {d64:e} {d7:e} {d1:e}");
        model.set_recurrence(true, 64); // restore the default for other tests sharing the model? (each model is fresh)
    }
}

#[test]
fn qwen3next_saved_loaded_and_copied_state_are_exact() {
    for name in ["qwen3nextmoe", "qwen35moe"] {
        let Some(g) = golden(name) else { continue };
        let prompt = ints(g.get("prompt").unwrap());
        let expect_sf = match g.get("stateFormat") {
            Some(Value::Str(s)) => s.as_str().to_string(),
            _ => continue,
        };
        let vocab = floats(g.get("logits").unwrap()).len();
        let next = [prompt[3], prompt[5]];
        let n = prompt.len();
        for dt in [KvDtype::F32, KvDtype::F16, KvDtype::Q8, KvDtype::Q4] {
            let Some(model) = load_model(name, opts(64, 16, dt)) else { continue };
            let sf = model.state_format().unwrap();
            assert!(sf.starts_with("qwen3next kv["), "{name} {dt}: {sf}");
            if dt == KvDtype::F32 {
                assert_eq!(sf, expect_sf, "{name}: state format vs Java");
            }
            let want_head = match dt {
                KvDtype::F32 => "qwen3next kv[f32 ",
                KvDtype::F16 => "qwen3next kv[f16 ",
                KvDtype::Q8 => "qwen3next kv[q8 ",
                KvDtype::Q4 => "qwen3next kv[q4 recent=64 ",
            };
            assert!(sf.starts_with(want_head), "{name} {dt}: state format prefix in '{sf}'");
            let mut a = model.new_slot().unwrap();
            let mut b = model.new_slot().unwrap();
            let mut c = model.new_slot().unwrap();
            model.forward(&mut *a, &prompt, 0, None).unwrap();
            let mut bytes = Vec::new();
            model.save_state(&*a, n, &mut bytes).unwrap();
            assert!(!bytes.is_empty());
            // saving at a length the state does not hold is refused
            let mut tmp = Vec::new();
            let e = model.save_state(&*a, n - 1, &mut tmp).unwrap_err().to_string();
            assert!(e.contains("the Qwen3-Next state holds 12 tokens, not 11"), "{e}");
            model.load_state(&mut *b, n, &mut std::io::Cursor::new(&bytes)).unwrap();
            model.copy_state_from(&mut *c, &*a, n).unwrap();
            let mut want = vec![0f32; vocab];
            let mut got = vec![0f32; vocab];
            model.forward(&mut *a, &next, n, Some(&mut want)).unwrap();
            model.forward(&mut *b, &next, n, Some(&mut got)).unwrap();
            assert_eq!(bits(&want), bits(&got), "{name} {dt}: loaded state continues bit-identically");
            model.forward(&mut *c, &next, n, Some(&mut got)).unwrap();
            assert_eq!(bits(&want), bits(&got), "{name} {dt}: copied state continues bit-identically");
            // the saved bytes are little-endian f32 state after the KV rows: format length check
            let st = &model.weights().arch;
            let Architecture::Qwen3Next(q) = st else { unreachable!() };
            let kv_layers = q.full_layers() + usize::from(model.weights().mtp.is_some());
            let gqa = &q.attention;
            let body = bytes.len();
            let state_floats = q.linear_layers() * (q.delta_net.conv_state_size() + q.delta_net.state_size());
            if dt != KvDtype::Q4 {
                let row_bytes = dt.row_bytes(gqa.kv_dim(), gqa.kv_heads);
                let want = 2 * kv_layers * n * row_bytes + state_floats * 4;
                assert_eq!(body, want, "{name} {dt}: saved state byte count");
            } else {
                // q4 writes packed rows plus its recent window; the recurrent state is the tail
                assert!(body > state_floats * 4, "{name}: saved q4 state too short");
            }
        }
    }
}

#[test]
fn qwen3next_rollback_restores_the_first_token_state() {
    let Some(model) = load_model("qwen35-mtp", opts(64, 16, KvDtype::F32)) else { return };
    let vocab = model.weights().arch.core().vocab_size;
    let prompt = PROMPT_QWEN;
    let n = prompt.len();
    let t0 = 7u32;
    let t1 = 12u32;
    // plain: prompt, then t0 at n, t1 at n+1
    let mut plain = model.new_slot().unwrap();
    model.forward(&mut *plain, &prompt, 0, None).unwrap();
    model.forward(&mut *plain, &[t0], n, None).unwrap();
    let mut want = vec![0f32; vocab];
    model.forward(&mut *plain, &[t1], n + 1, Some(&mut want)).unwrap();
    // verify pass: checkpoint, feed [t0, t1], rollback to 1 token, feed t1 again
    let mut slot = model.new_slot().unwrap();
    model.forward(&mut *slot, &prompt, 0, None).unwrap();
    model.checkpoint_state(&mut *slot).unwrap();
    let mut rows = vec![0f32; 2 * vocab];
    model.forward_all(&mut *slot, &[t0, t1], n, &mut rows, vocab).unwrap();
    model.rollback_state(&mut *slot, 1).unwrap();
    let mut got = vec![0f32; vocab];
    model.forward(&mut *slot, &[t1], n + 1, Some(&mut got)).unwrap();
    assert_eq!(bits(&want), bits(&got), "rollback(1) + t1 equals feeding t0 then t1");
    // the verification pass's last token logits equal the plain continuation within rounding
    let d = rel(&rows[vocab..], &want);
    assert!(d <= 1e-3, "verification pass row vs plain {d:e}");
}

#[test]
fn qwen3next_embeddings_and_custom_rope_positions() {
    let Some(model) = load_model("qwen35-mtp", opts(64, 16, KvDtype::F32)) else { return };
    let vocab = model.weights().arch.core().vocab_size;
    let dim = model.weights().arch.core().dim;
    let seq = [10u32, 20, 30, 40, 12, 13];
    assert!(model.supports_embeds());
    let mut want = vec![0f32; vocab];
    let mut slot = model.new_slot().unwrap();
    model.forward(&mut *slot, &seq, 0, Some(&mut want)).unwrap();
    let mut rows = vec![0f32; seq.len() * dim];
    for (i, &tok) in seq.iter().enumerate() {
        model.weights().embed.dequantize_row(tok as usize, &mut rows[i * dim..(i + 1) * dim]);
    }
    let mut slot = model.new_slot().unwrap();
    let mut got = vec![0f32; vocab];
    model.forward_embeds(&mut *slot, &rows, seq.len(), 0, None, Some(&mut got)).unwrap();
    assert_eq!(bits(&want), bits(&got), "forward_embeds equals forward(ids) bit for bit");
    let e = model.forward_embeds(&mut *slot, &rows, seq.len(), 0, Some(&[&[0.0f32; 1]]), None).unwrap_err().to_string();
    assert!(e.contains("deepstack features belong to Qwen3-VL"), "{e}");

    let ctx = 64usize;
    let ident: Vec<i32> = (0..ctx as i32).collect();
    let p = RopePositions::new(ident.clone(), ident.clone(), ident.clone(), Some(ident.clone()), [3, 3, 2], true, 0).unwrap();
    let mut slot = model.new_slot().unwrap();
    assert!(model.set_rope_positions(&mut *slot, 0, Some(&p)).unwrap());
    // (Java's setRopePositions marks the rows custom whatever position values it is given; the logits are what matter)
    let mut same = vec![0f32; vocab];
    model.forward(&mut *slot, &seq, 0, Some(&mut same)).unwrap();
    assert_eq!(bits(&want), bits(&same), "identity M-RoPE positions match plain logits");
    let shifted: Vec<i32> = (0..ctx as i32).map(|i| if i < 2 { i } else { i + 7 }).collect();
    let ps = RopePositions::new(shifted.clone(), shifted.clone(), shifted.clone(), Some(shifted.clone()), [3, 3, 2], true, -7).unwrap();
    assert!(model.set_rope_positions(&mut *slot, 0, Some(&ps)).unwrap());
    assert!(slot.rope_positions_custom());
    let mut moved = vec![0f32; vocab];
    model.forward(&mut *slot, &seq, 0, Some(&mut moved)).unwrap();
    assert!(max_diff(&want, &moved) > 1e-3, "shifted positions must change logits");
    assert!(model.set_rope_positions(&mut *slot, 0, None).unwrap());
    assert!(!slot.rope_positions_custom());
    let mut back = vec![0f32; vocab];
    model.forward(&mut *slot, &seq, 0, Some(&mut back)).unwrap();
    assert_eq!(bits(&want), bits(&back), "plain positions restored");
}

#[test]
fn qwen35_mtp_head_chunks_draft_rollback_and_golden() {
    let Some(g) = golden("qwen35-mtp") else { return };
    let Some(model) = load_model("qwen35-mtp", opts(64, 16, KvDtype::F32)) else { return };
    let vocab = model.weights().arch.core().vocab_size;
    let prompt = PROMPT_QWEN;
    assert!(model.has_mtp());
    let mtp_expect = floats(g.get("mtpLogits").unwrap());
    let tok = g.get("mtpToken").unwrap().as_i64().unwrap() as u32;

    let mut guesses = Vec::new();
    for feeds in [&[12usize][..], &[5, 4, 3][..], &[1][..]] {
        let mut slot = model.new_slot().unwrap();
        model.enable_mtp(&mut *slot, true).unwrap();
        let mut pos = 0;
        let mut i = 0;
        let mut sink = vec![0f32; vocab];
        while pos < prompt.len() {
            let step = feeds[i.min(feeds.len() - 1)].min(prompt.len() - pos);
            i += 1;
            model.forward(&mut *slot, &prompt[pos..pos + step], pos, Some(&mut sink)).unwrap();
            pos += step;
        }
        assert!(slot.mtp_ready(), "the head follows the state after the prompt");
        let mut d = vec![0f32; vocab];
        model.mtp_draft(&mut *slot, tok, &mut d).unwrap();
        guesses.push(d);
    }
    let d1 = max_diff(&guesses[0], &guesses[1]);
    let d2 = max_diff(&guesses[0], &guesses[2]);
    assert!(d1 < 1e-5 && d2 < 1e-5, "MTP guess independent of how the prompt was fed: {d1:e}, {d2:e}");
    let r = rel(&mtp_expect, &guesses[0]);
    assert!(r <= 1e-3, "MTP draft logits vs Java {r:e}");
    let mut slot = model.new_slot().unwrap();
    model.enable_mtp(&mut *slot, true).unwrap();
    let mut sink = vec![0f32; vocab];
    model.forward(&mut *slot, &prompt, 0, Some(&mut sink)).unwrap();
    let mut other = vec![0f32; vocab];
    model.mtp_draft(&mut *slot, tok + 1, &mut other).unwrap();
    assert!(max_diff(&guesses[0], &other) > 1e-3, "the head's guess depends on the token it is given");
    model.enable_mtp(&mut *slot, false).unwrap();
    assert!(!slot.mtp_ready());
    let e = model.mtp_draft(&mut *slot, tok, &mut other).unwrap_err().to_string();
    assert!(e.contains("the multi-token-prediction head does not follow the state"), "{e}");

    // MTP + rollback: after restoring the first token of a two-token pass, the head drafts from the same state
    let n = prompt.len();
    let (t0, t1) = (7u32, 12u32);
    let mut plain = model.new_slot().unwrap();
    model.enable_mtp(&mut *plain, true).unwrap();
    model.forward(&mut *plain, &prompt, 0, None).unwrap();
    model.forward(&mut *plain, &[t0], n, None).unwrap();
    let mut want = vec![0f32; vocab];
    model.mtp_draft(&mut *plain, tok, &mut want).unwrap();
    let mut slot = model.new_slot().unwrap();
    model.enable_mtp(&mut *slot, true).unwrap();
    model.forward(&mut *slot, &prompt, 0, None).unwrap();
    model.checkpoint_state(&mut *slot).unwrap();
    let mut rows = vec![0f32; 2 * vocab];
    model.forward_all(&mut *slot, &[t0, t1], n, &mut rows, vocab).unwrap();
    model.rollback_state(&mut *slot, 1).unwrap();
    assert!(slot.mtp_ready());
    let mut got = vec![0f32; vocab];
    model.mtp_draft(&mut *slot, tok, &mut got).unwrap();
    assert_eq!(bits(&want), bits(&got), "MTP guess after rollback equals plain t0 pass");

    // a model without the head refuses MTP
    let Some(no_mtp) = load_model("qwen3nextmoe", opts(64, 16, KvDtype::F32)) else { return };
    assert!(!no_mtp.has_mtp());
    let mut slot = no_mtp.new_slot().unwrap();
    let e = no_mtp.enable_mtp(&mut *slot, true).unwrap_err().to_string();
    assert!(e.contains("the model has no multi-token-prediction head"), "{e}");
    let e = no_mtp.mtp_draft(&mut *slot, tok, &mut other).unwrap_err().to_string();
    assert!(e.contains("the model has no multi-token-prediction head"), "{e}");
}

#[test]
fn qwen3next_attention_batch_style_state_reader_paged_notes() {
    // Qwen3-Next / Mamba / hybrid models keep a recurrent state: the paged pool is refused at construction, and the
    // backend has no state reader for save-while-serving.
    let Some(model) = load_model("qwen3nextmoe", opts(64, 16, KvDtype::F32)) else { return };
    let slot = model.new_slot().unwrap();
    assert!(slot.state_reader().is_none());
    assert!(!model.can_save_while_serving());
    let Some(mamba) = load_model("mamba", opts(64, 16, KvDtype::F32)) else { return };
    assert!(mamba.new_slot().unwrap().state_reader().is_none());
}
