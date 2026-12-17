//! Port of `GgufTinyWrite.java` and the writer half of `GgufQwenNextTest.java`: the tiny Qwen3-Next / Qwen3.5 GGUF
//! files (with a vocabulary, so llama.cpp can load them) for comparing the engine with llama.cpp on the same file.
//!
//! `GgufTinyWrite qwen35|qwen35moe|qwen3next out.gguf [q8|f32|deq [ba]] [focus|allmoe|zero=...|template=FILE|layers=N|interval=N]`
#![allow(clippy::collapsible_if, clippy::manual_is_multiple_of, clippy::needless_range_loop)]
#![forbid(unsafe_code)]

use crate::gguf_writer::GgufWriter;
use crate::hf_to_gguf::{dequant_q8, q8_blocks};
use indexmap::IndexMap;
use jllm_formats::GgmlType;
use std::path::Path;

const VOCAB: usize = 96;
const DIM: usize = 128;
const HEADS: usize = 4;
const KV: usize = 2;
const HD: usize = 64;
const FF: usize = 192;
const NK: usize = 2;
const NV: usize = 4;
const DK: usize = 32;
const DV: usize = 32;
const KC: usize = 4;
const EXPERTS: usize = 4;
const TOPK: usize = 2;
const MOE_DIM: usize = 32;
const SHARED: usize = 64;
const ROT: usize = 16;
const CONV_DIM: usize = 2 * NK * DK + NV * DV;

/// Java `java.util.Random` (the LCG); the normal draws are Box-Muller instead of JDK 17+'s modified ziggurat, so the
/// random tiny weights are deterministic but not byte-identical to Java (valid GGUF files of the same shapes).
struct JavaRandom {
    seed: u64,
    next_gaussian: f64,
    have_next: bool,
}

impl JavaRandom {
    fn new(seed: i64) -> JavaRandom {
        JavaRandom {
            seed: ((seed as u64) ^ 0x5DEECE66D) & ((1u64 << 48) - 1),
            next_gaussian: 0.0,
            have_next: false,
        }
    }

    fn next(&mut self, bits: u32) -> i32 {
        self.seed = (self.seed.wrapping_mul(0x5DEECE66D).wrapping_add(0xB)) & ((1u64 << 48) - 1);
        (self.seed >> (48 - bits)) as i32
    }

    #[allow(dead_code)]
    fn next_int_bound(&mut self, bound: i32) -> i32 {
        if bound <= 0 {
            return 0;
        }
        if (bound & (bound - 1)) == 0 {
            return (((bound as i64) * (self.next(31) as i64)) >> 31) as i32;
        }
        loop {
            let bits = self.next(31);
            let val = bits % bound;
            if bits.wrapping_sub(val).wrapping_add(bound - 1) >= 0 {
                return val;
            }
        }
    }

    fn next_double(&mut self) -> f64 {
        (((self.next(26) as u64) << 27) + self.next(27) as u64) as f64 / (1u64 << 53) as f64
    }

    #[allow(dead_code)]
    fn next_boolean(&mut self) -> bool {
        self.next(1) != 0
    }

    fn next_gaussian(&mut self) -> f64 {
        if self.have_next {
            self.have_next = false;
            return self.next_gaussian;
        }
        loop {
            let v1 = 2.0 * self.next_double() - 1.0;
            let v2 = 2.0 * self.next_double() - 1.0;
            let s = v1 * v1 + v2 * v2;
            if s < 1.0 && s != 0.0 {
                let mul = (-2.0 * s.ln() / s).sqrt();
                self.next_gaussian = v2 * mul;
                self.have_next = true;
                return v1 * mul;
            }
        }
    }
}

#[derive(Clone)]
pub struct Settings {
    pub layers: usize,
    pub interval: usize,
    pub quantize_ba: bool,
    pub with_vocab: bool,
    pub chat_template: Option<String>,
    pub focus: bool,
    pub all_moe: bool,
    pub zero: Option<String>,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { layers: 4, interval: 2, quantize_ba: false, with_vocab: true, chat_template: None, focus: false, all_moe: false, zero: None }
    }
}

#[derive(Clone)]
pub struct Tiny {
    moe: bool,
    hf: IndexMap<String, (Vec<i64>, Vec<f32>)>,
}

fn rnd(r: &mut JavaRandom, n: usize, std: f64, base: f64) -> Vec<f32> {
    (0..n).map(|_| (base + r.next_gaussian() * std) as f32).collect()
}

fn mat(r: &mut JavaRandom, t: &mut IndexMap<String, (Vec<i64>, Vec<f32>)>, name: &str, shape: &[i64]) {
    let mut n = 1usize;
    for d in shape {
        n *= *d as usize;
    }
    let std = if name.contains("in_proj_ba") || name.contains("mlp.gate.") { 0.3 } else { 0.1 };
    t.insert(name.to_string(), (shape.to_vec(), rnd(r, n, std, 0.0)));
}

fn vec_rand(r: &mut JavaRandom, t: &mut IndexMap<String, (Vec<i64>, Vec<f32>)>, name: &str, shape: &[i64]) {
    let base = if name.ends_with("linear_attn.norm.weight") { 1.0 } else { 0.0 };
    t.insert(name.to_string(), (shape.to_vec(), rnd(r, shape[0] as usize, 0.1, base)));
}

fn mlp(r: &mut JavaRandom, t: &mut IndexMap<String, (Vec<i64>, Vec<f32>)>, p: &str, inter: usize) {
    mat(r, t, &format!("{p}gate_proj.weight"), &[inter as i64, DIM as i64]);
    mat(r, t, &format!("{p}up_proj.weight"), &[inter as i64, DIM as i64]);
    mat(r, t, &format!("{p}down_proj.weight"), &[DIM as i64, inter as i64]);
}

fn full(l: usize, s: &Settings) -> bool {
    (l + 1) % s.interval == 0
}

fn tiny(moe: bool, seed: i64, s: &Settings) -> Tiny {
    let mut r = JavaRandom::new(seed);
    let mut t: IndexMap<String, (Vec<i64>, Vec<f32>)> = IndexMap::new();
    mat(&mut r, &mut t, "model.embed_tokens.weight", &[VOCAB as i64, DIM as i64]);
    for l in 0..s.layers {
        let p = format!("model.layers.{l}.");
        vec_rand(&mut r, &mut t, &format!("{p}input_layernorm.weight"), &[DIM as i64]);
        vec_rand(&mut r, &mut t, &format!("{p}post_attention_layernorm.weight"), &[DIM as i64]);
        if full(l, s) {
            let a = format!("{p}self_attn.");
            mat(&mut r, &mut t, &format!("{a}q_proj.weight"), &[(HEADS * HD * 2) as i64, DIM as i64]);
            mat(&mut r, &mut t, &format!("{a}k_proj.weight"), &[(KV * HD) as i64, DIM as i64]);
            mat(&mut r, &mut t, &format!("{a}v_proj.weight"), &[(KV * HD) as i64, DIM as i64]);
            mat(&mut r, &mut t, &format!("{a}o_proj.weight"), &[DIM as i64, (HEADS * HD) as i64]);
            vec_rand(&mut r, &mut t, &format!("{a}q_norm.weight"), &[HD as i64]);
            vec_rand(&mut r, &mut t, &format!("{a}k_norm.weight"), &[HD as i64]);
        } else {
            let a = format!("{p}linear_attn.");
            mat(&mut r, &mut t, &format!("{a}in_proj_qkvz.weight"), &[(2 * NK * DK + 2 * NV * DV) as i64, DIM as i64]);
            mat(&mut r, &mut t, &format!("{a}in_proj_ba.weight"), &[(2 * NV) as i64, DIM as i64]);
            t.insert(format!("{a}conv1d.weight"), (vec![CONV_DIM as i64, 1, KC as i64], rnd(&mut r, CONV_DIM * KC, 0.4, 0.0)));
            t.insert(format!("{a}dt_bias"), (vec![NV as i64], rnd(&mut r, NV, 0.8, 0.0)));
            let mut a_log = vec![0f32; NV];
            for i in 0..NV {
                a_log[i] = (0.1 + 7.9 * r.next_double()).ln() as f32;
            }
            t.insert(format!("{a}A_log"), (vec![NV as i64], a_log));
            vec_rand(&mut r, &mut t, &format!("{a}norm.weight"), &[DV as i64]);
            mat(&mut r, &mut t, &format!("{a}out_proj.weight"), &[DIM as i64, (NV * DV) as i64]);
        }
        if moe && (s.all_moe || l != 0) {
            mat(&mut r, &mut t, &format!("{p}mlp.gate.weight"), &[EXPERTS as i64, DIM as i64]);
            for e in 0..EXPERTS {
                mlp(&mut r, &mut t, &format!("{p}mlp.experts.{e}."), MOE_DIM);
            }
            mlp(&mut r, &mut t, &format!("{p}mlp.shared_expert."), SHARED);
            mat(&mut r, &mut t, &format!("{p}mlp.shared_expert_gate.weight"), &[1, DIM as i64]);
        } else {
            mlp(&mut r, &mut t, &format!("{p}mlp."), FF);
        }
    }
    vec_rand(&mut r, &mut t, "model.norm.weight", &[DIM as i64]);
    mat(&mut r, &mut t, "lm_head.weight", &[VOCAB as i64, DIM as i64]);
    Tiny { moe, hf: t }
}

// ------------------------------------------------------------------ llama.cpp's converter

fn rows(w: &[f32], cols: usize, src: &[usize]) -> Vec<f32> {
    let mut out = vec![0f32; src.len() * cols];
    for (i, &s) in src.iter().enumerate() {
        out[i * cols..(i + 1) * cols].copy_from_slice(&w[s * cols..(s + 1) * cols]);
    }
    out
}

fn range(from: usize, n: usize) -> Vec<usize> {
    (0..n).map(|i| from + i).collect()
}

/// Unit `p = i * NK + g` (tiled) takes unit `g * r + i` (grouped); `unit` elements each.
fn tile(units: usize, unit: usize, offset: usize) -> Vec<usize> {
    let r = NV / NK;
    let mut src = vec![0usize; units * unit];
    for p in 0..units {
        let g = p % NK;
        let i = p / NK;
        for k in 0..unit {
            src[p * unit + k] = offset + (g * r + i) * unit + k;
        }
    }
    src
}

fn concat(parts: &[&[usize]]) -> Vec<usize> {
    let mut out = Vec::new();
    for p in parts {
        out.extend_from_slice(p);
    }
    out
}

fn plus_one(w: &[f32]) -> Vec<f32> {
    w.iter().map(|x| x + 1f32).collect()
}

fn reverse_dims(shape: &[i64]) -> Vec<i64> {
    shape.iter().rev().copied().collect()
}

fn convert(t: &Tiny, qwen35: bool, s: &Settings) -> IndexMap<String, (Vec<i64>, Vec<f32>)> {
    let mut out: IndexMap<String, (Vec<i64>, Vec<f32>)> = IndexMap::new();
    let r = NV / NK;
    for (hf, (shape, data)) in &t.hf {
        let data = data.clone();
        let shape = shape.clone();
        if !hf.starts_with("model.layers.") {
            let name = match hf.as_str() {
                "model.embed_tokens.weight" => "token_embd.weight",
                "lm_head.weight" => "output.weight",
                "model.norm.weight" => "output_norm.weight",
                other => panic!("unmapped {other}"),
            };
            let d = if hf == "model.norm.weight" { plus_one(&data) } else { data };
            out.insert(name.to_string(), (shape, d));
            continue;
        }
        let rest_full = hf.strip_prefix("model.layers.").unwrap();
        let (li, rest) = rest_full.split_once('.').unwrap();
        let b = format!("blk.{li}.");
        match rest {
            "input_layernorm.weight" => { out.insert(format!("{b}attn_norm.weight"), (shape, plus_one(&data))); }
            "post_attention_layernorm.weight" => { out.insert(format!("{b}post_attention_norm.weight"), (shape, plus_one(&data))); }
            "self_attn.q_norm.weight" => { out.insert(format!("{b}attn_q_norm.weight"), (shape, plus_one(&data))); }
            "self_attn.k_norm.weight" => { out.insert(format!("{b}attn_k_norm.weight"), (shape, plus_one(&data))); }
            "self_attn.q_proj.weight" => { out.insert(format!("{b}attn_q.weight"), (shape, data)); }
            "self_attn.k_proj.weight" => { out.insert(format!("{b}attn_k.weight"), (shape, data)); }
            "self_attn.v_proj.weight" => { out.insert(format!("{b}attn_v.weight"), (shape, data)); }
            "self_attn.o_proj.weight" => { out.insert(format!("{b}attn_output.weight"), (shape, data)); }
            "linear_attn.in_proj_qkvz.weight" => {
                let group = 2 * DK + 2 * r * DV;
                let mut q = vec![0usize; NK * DK];
                let mut k = vec![0usize; NK * DK];
                let mut v = vec![0usize; NV * DV];
                let mut z = vec![0usize; NV * DV];
                for g in 0..NK {
                    for i in 0..DK {
                        q[g * DK + i] = g * group + i;
                        k[g * DK + i] = g * group + DK + i;
                    }
                    for i in 0..r * DV {
                        v[g * r * DV + i] = g * group + 2 * DK + i;
                        z[g * r * DV + i] = g * group + 2 * DK + r * DV + i;
                    }
                }
                let mut qkv = rows(&data, DIM, &concat(&[&q, &k, &v]));
                let mut zz = rows(&data, DIM, &z);
                if qwen35 {
                    let all_qk = concat(&[&range(0, 2 * NK * DK), &tile(NV, DV, 2 * NK * DK)]);
                    qkv = rows(&qkv, DIM, &all_qk);
                    let tl = tile(NV, DV, 0);
                    zz = rows(&zz, DIM, &tl);
                }
                out.insert(format!("{b}attn_qkv.weight"), (vec![CONV_DIM as i64, DIM as i64], qkv));
                out.insert(format!("{b}attn_gate.weight"), (vec![(NV * DV) as i64, DIM as i64], zz));
            }
            "linear_attn.in_proj_ba.weight" => {
                if qwen35 {
                    let mut bb = vec![0usize; NV];
                    let mut aa = vec![0usize; NV];
                    for g in 0..NK {
                        for j in 0..r {
                            bb[g * r + j] = g * 2 * r + j;
                            aa[g * r + j] = g * 2 * r + r + j;
                        }
                    }
                    let beta = rows(&rows(&data, DIM, &bb), DIM, &tile(NV, 1, 0));
                    let alpha = rows(&rows(&data, DIM, &aa), DIM, &tile(NV, 1, 0));
                    out.insert(format!("{b}ssm_beta.weight"), (vec![NV as i64, DIM as i64], beta));
                    out.insert(format!("{b}ssm_alpha.weight"), (vec![NV as i64, DIM as i64], alpha));
                } else {
                    out.insert(format!("{b}ssm_ba.weight"), (shape, data));
                }
            }
            "linear_attn.conv1d.weight" => {
                let c = if qwen35 {
                    let all = concat(&[&range(0, 2 * NK * DK), &tile(NV, DV, 2 * NK * DK)]);
                    rows(&data, KC, &all)
                } else {
                    data
                };
                out.insert(format!("{b}ssm_conv1d.weight"), (vec![CONV_DIM as i64, KC as i64], c));
            }
            "linear_attn.A_log" => {
                let a: Vec<f32> = data.iter().map(|&x| -(x as f64).exp() as f32).collect();
                let d = if qwen35 { rows(&a, 1, &tile(NV, 1, 0)) } else { a };
                out.insert(format!("{b}ssm_a"), (shape, d));
            }
            "linear_attn.dt_bias" => {
                let d = if qwen35 { rows(&data, 1, &tile(NV, 1, 0)) } else { data };
                out.insert(format!("{b}ssm_dt.bias"), (shape, d));
            }
            "linear_attn.norm.weight" => { out.insert(format!("{b}ssm_norm.weight"), (shape, data)); }
            "linear_attn.out_proj.weight" => {
                let mut o = data;
                if qwen35 {
                    let cols = tile(NV, DV, 0);
                    let mut n = vec![0f32; o.len()];
                    for row in 0..DIM {
                        for c in 0..cols.len() {
                            n[row * NV * DV + c] = o[row * NV * DV + cols[c]];
                        }
                    }
                    o = n;
                }
                out.insert(format!("{b}ssm_out.weight"), (shape, o));
            }
            "mlp.gate_proj.weight" => { out.insert(format!("{b}ffn_gate.weight"), (shape, data)); }
            "mlp.up_proj.weight" => { out.insert(format!("{b}ffn_up.weight"), (shape, data)); }
            "mlp.down_proj.weight" => { out.insert(format!("{b}ffn_down.weight"), (shape, data)); }
            "mlp.gate.weight" => { out.insert(format!("{b}ffn_gate_inp.weight"), (shape, data)); }
            "mlp.shared_expert.gate_proj.weight" => { out.insert(format!("{b}ffn_gate_shexp.weight"), (shape, data)); }
            "mlp.shared_expert.up_proj.weight" => { out.insert(format!("{b}ffn_up_shexp.weight"), (shape, data)); }
            "mlp.shared_expert.down_proj.weight" => { out.insert(format!("{b}ffn_down_shexp.weight"), (shape, data)); }
            "mlp.shared_expert_gate.weight" => { out.insert(format!("{b}ffn_gate_inp_shexp.weight"), (shape, data)); }
            other => {
                if !other.starts_with("mlp.experts.") {
                    panic!("unmapped {hf}");
                }
            }
        }
    }
    if qwen35 && !t.moe {
        let mut mr = JavaRandom::new(99);
        let b = format!("blk.{}.", s.layers);
        let mut put = |out: &mut IndexMap<String, (Vec<i64>, Vec<f32>)>, name: String, shape: Vec<i64>, std: f64, base: f64| {
            let mut n = 1usize;
            for d in &shape {
                n *= *d as usize;
            }
            out.insert(name, (shape, rnd(&mut mr, n, std, base)));
        };
        put(&mut out, format!("{b}nextn.eh_proj.weight"), vec![DIM as i64, (2 * DIM) as i64], 0.08, 0.0);
        put(&mut out, format!("{b}nextn.enorm.weight"), vec![DIM as i64], 0.1, 1.0);
        put(&mut out, format!("{b}nextn.hnorm.weight"), vec![DIM as i64], 0.1, 1.0);
        put(&mut out, format!("{b}nextn.shared_head_norm.weight"), vec![DIM as i64], 0.1, 1.0);
        put(&mut out, format!("{b}attn_norm.weight"), vec![DIM as i64], 0.1, 1.0);
        put(&mut out, format!("{b}post_attention_norm.weight"), vec![DIM as i64], 0.1, 1.0);
        put(&mut out, format!("{b}attn_q.weight"), vec![(HEADS * HD * 2) as i64, DIM as i64], 0.1, 0.0);
        put(&mut out, format!("{b}attn_k.weight"), vec![(KV * HD) as i64, DIM as i64], 0.1, 0.0);
        put(&mut out, format!("{b}attn_v.weight"), vec![(KV * HD) as i64, DIM as i64], 0.1, 0.0);
        put(&mut out, format!("{b}attn_output.weight"), vec![DIM as i64, (HEADS * HD) as i64], 0.1, 0.0);
        put(&mut out, format!("{b}attn_q_norm.weight"), vec![HD as i64], 0.1, 1.0);
        put(&mut out, format!("{b}attn_k_norm.weight"), vec![HD as i64], 0.1, 1.0);
        put(&mut out, format!("{b}ffn_gate.weight"), vec![FF as i64, DIM as i64], 0.1, 0.0);
        put(&mut out, format!("{b}ffn_up.weight"), vec![FF as i64, DIM as i64], 0.1, 0.0);
        put(&mut out, format!("{b}ffn_down.weight"), vec![DIM as i64, FF as i64], 0.1, 0.0);
    }
    if t.moe {
        for l in if s.all_moe { 0 } else { 1 }..s.layers {
            let p0 = format!("model.layers.{l}.mlp.experts.");
            for (part, out_name) in [
                ("gate_proj", "ffn_gate_exps"),
                ("up_proj", "ffn_up_exps"),
                ("down_proj", "ffn_down_exps"),
            ] {
                let down = part == "down_proj";
                let rows_n = if down { DIM } else { MOE_DIM };
                let cols = if down { MOE_DIM } else { DIM };
                let mut all = Vec::with_capacity(EXPERTS * rows_n * cols);
                for e in 0..EXPERTS {
                    let (_, d) = t.hf.get(&format!("{p0}{e}.{part}.weight")).expect("expert tensor");
                    all.extend_from_slice(d);
                }
                out.insert(
                    format!("blk.{l}.{out_name}.weight"),
                    (vec![EXPERTS as i64, rows_n as i64, cols as i64], all),
                );
            }
        }
    }
    out
}

fn quantizable(name: &str, shape: &[i64], s: &Settings) -> bool {
    (shape.len() == 2 || shape.len() == 3)
        && !name.contains("ssm_conv1d")
        && !name.contains("ffn_gate_inp")
        && (s.quantize_ba || !(name.contains("ssm_beta") || name.contains("ssm_alpha") || name.contains("ssm_ba")))
}

fn meta(qwen35: bool, moe: bool, s: &Settings) -> GgufWriter {
    let arch = if qwen35 {
        if moe { "qwen35moe" } else { "qwen35" }
    } else {
        "qwen3next"
    };
    let a = format!("{arch}.");
    let mut w = GgufWriter::new();
    w.str("general.architecture", arch).str("general.name", &format!("tiny-{arch}"));
    let block_count = s.layers + if qwen35 && !moe { 1 } else { 0 };
    w.u32(&format!("{a}block_count"), block_count as u32)
        .u32(&format!("{a}embedding_length"), DIM as u32)
        .u32(&format!("{a}feed_forward_length"), FF as u32)
        .u32(&format!("{a}attention.head_count"), HEADS as u32)
        .u32(&format!("{a}attention.head_count_kv"), KV as u32)
        .u32(&format!("{a}context_length"), 512)
        .f32(&format!("{a}rope.freq_base"), 1000000f32)
        .f32(&format!("{a}attention.layer_norm_rms_epsilon"), 1e-6f32)
        .u32(&format!("{a}attention.key_length"), HD as u32)
        .u32(&format!("{a}attention.value_length"), HD as u32)
        .u32(&format!("{a}rope.dimension_count"), ROT as u32)
        .u32(&format!("{a}ssm.conv_kernel"), KC as u32)
        .u32(&format!("{a}ssm.state_size"), DK as u32)
        .u32(&format!("{a}ssm.group_count"), NK as u32)
        .u32(&format!("{a}ssm.time_step_rank"), NV as u32)
        .u32(&format!("{a}ssm.inner_size"), (NV * DV) as u32)
        .u32(&format!("{a}full_attention_interval"), s.interval as u32)
        .u32("tokenizer.ggml.bos_token_id", 1)
        .u32("tokenizer.ggml.eos_token_id", 2);
    if qwen35 {
        w.i32s(&format!("{a}rope.dimension_sections"), &[3, 3, 2, 0]);
        if !moe {
            w.u32(&format!("{a}nextn_predict_layers"), 1);
        }
    }
    if moe {
        w.u32(&format!("{a}expert_count"), EXPERTS as u32)
            .u32(&format!("{a}expert_used_count"), TOPK as u32)
            .u32(&format!("{a}expert_feed_forward_length"), MOE_DIM as u32)
            .u32(&format!("{a}expert_shared_feed_forward_length"), SHARED as u32);
    }
    if s.with_vocab {
        let tokens: Vec<String> = (0..VOCAB).map(|i| format!("t{i}")).collect();
        let types = vec![1i32; VOCAB];
        let merges: Vec<String> = Vec::new();
        w.str("tokenizer.ggml.model", "gpt2")
            .str("tokenizer.ggml.pre", "qwen35")
            .strings("tokenizer.ggml.tokens", &tokens)
            .i32s("tokenizer.ggml.token_type", &types)
            .strings("tokenizer.ggml.merges", &merges);
        if let Some(tpl) = &s.chat_template {
            w.str("tokenizer.chat_template", tpl);
        }
    }
    w
}

/// Writes the GGUF file; `q8`: quantizable matrices as Q8_0 blocks, their dequantized values stored in `effective`.
pub fn write(
    p: &Path,
    t: &Tiny,
    qwen35: bool,
    q8: bool,
    effective: &mut IndexMap<String, Vec<f32>>,
    use_effective: bool,
    s: &Settings,
) -> Result<(), String> {
    let mut w = meta(qwen35, t.moe, s);
    for (name, (shape, d0)) in convert(t, qwen35, s) {
        let mut data = if use_effective {
            effective.get(&name).cloned().ok_or_else(|| format!("no effective values for {name}"))?
        } else {
            d0
        };
        if s.focus && name == "output.weight" {
            for tkn in [10usize, 20, 30, 40] {
                for j in 0..DIM {
                    data[tkn * DIM + j] *= 6f32;
                }
            }
        }
        if let Some(z) = &s.zero {
            if z.split(',').any(|frag| name.contains(frag)) {
                data = vec![0f32; data.len()];
            }
        }
        let dims = reverse_dims(&shape);
        if q8 && quantizable(&name, &shape, s) {
            let blocks = q8_blocks(&data);
            effective.insert(name.clone(), dequant_q8(&blocks));
            w.tensor(&name, GgmlType::Q8_0, &dims, blocks);
        } else {
            effective.entry(name.clone()).or_insert_with(|| data.clone());
            w.f32_tensor(&name, &dims, &data);
        }
    }
    w.write(p).map_err(|e| format!("{}: {e}", p.display()))
}

fn java_hash_code(s: &str) -> i32 {
    let mut h: i32 = 0;
    for u in s.encode_utf16() {
        h = h.wrapping_mul(31).wrapping_add(u as i32);
    }
    h
}

/// CLI of `GgufTinyWrite`.
pub fn main(args: &[String]) -> Result<(), (i32, String)> {
    if args.is_empty() {
        return Err((1, "usage: GgufTinyWrite qwen35|qwen3next out.gguf [q8|f32|deq [ba]]".to_string()));
    }
    let mut s = Settings::default();
    for a in args {
        if let Some(v) = a.strip_prefix("layers=") {
            s.layers = v.parse::<usize>().map_err(|_| (1, format!("layers={v}")))?;
        } else if let Some(v) = a.strip_prefix("template=") {
            s.chat_template = Some(std::fs::read_to_string(v).map_err(|e| (1, format!("{v}: {e}")))?);
        } else if a == "focus" {
            s.focus = true;
        } else if a == "allmoe" {
            s.all_moe = true;
        } else if let Some(v) = a.strip_prefix("zero=") {
            s.zero = Some(v.to_string());
        } else if let Some(v) = a.strip_prefix("interval=") {
            s.interval = v.parse::<usize>().map_err(|_| (1, format!("interval={v}")))?;
        }
    }
    s.with_vocab = true;
    s.quantize_ba = args.len() > 3 && args[3] == "ba";
    let qwen35 = args[0].starts_with("qwen35");
    let moe = args[0] != "qwen35";
    let t = tiny(moe, 7 + java_hash_code(&args[0]) as i64, &s);
    let mut q8 = args.len() > 2 && args[2] != "f32";
    if args.len() > 2 && args[2] == "deq" {
        let mut eff = IndexMap::new();
        let tmp = format!("{}.tmp", args[1]);
        write(Path::new(&tmp), &t, qwen35, true, &mut eff, false, &s).map_err(|e| (1, e))?;
        write(Path::new(&args[1]), &t, qwen35, false, &mut eff, true, &s).map_err(|e| (1, e))?;
        std::fs::remove_file(&tmp).map_err(|e| (1, e.to_string()))?;
        q8 = false;
    } else {
        write(Path::new(&args[1]), &t, qwen35, q8, &mut IndexMap::new(), false, &s).map_err(|e| (1, e))?;
    }
    let _ = q8;
    println!("wrote {}", args[1]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_qwen35_q8_file_opens_as_a_qwen3next_model() {
        let out = std::env::temp_dir().join(format!("gguf-tiny-write-test-{}.gguf", std::process::id()));
        let _ = std::fs::remove_file(&out);
        let args: Vec<String> = vec!["qwen35".into(), out.to_string_lossy().into_owned(), "q8".into(), "ba".into()];
        main(&args).expect("gguf-tiny-write");
        let g = jllm_model::gguf::GgufModel::open(&out).expect("written GGUF opens");
        assert!(g.architecture().core().architecture.contains("Qwen3Next") || g.architecture().core().architecture.contains("Qwen3.5"), "{}", g.architecture().core().architecture);
        let bytes = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
        let _ = std::fs::remove_file(&out);
        assert!(bytes > 100_000, "tiny qwen35 q8 GGUF has tensor data ({bytes} bytes)");
    }

    #[test]
    fn bad_arguments_return_an_error() {
        let err = main(&["qwen35".into(), "/nonexistent-dir/out.gguf".into(), "q8".into()]);
        assert!(err.is_err());
    }
}
