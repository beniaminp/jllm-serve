//! Port of `HfToGguf.java`: a re-implementation, for tests, of what llama.cpp's `convert_hf_to_gguf.py`
//! (tag b11669) writes for the model families jllm runs, applied to tiny random Hugging Face checkpoints.
//!
//! It writes the same metadata keys, tensor names, dimension order, q/k permutation (llama), `+1` on Gemma's norms,
//! `-exp(A_log)` for Mamba, the split of DeepSeek's `kv_b_proj` into `attn_k_b` / `attn_v_b`, merged experts,
//! `rope_freqs` / `rope_factors_*` tensors and the tensors forced to F32.
#![allow(clippy::collapsible_if, clippy::needless_range_loop, clippy::manual_is_multiple_of, clippy::explicit_counter_loop, clippy::if_same_then_else)]
#![forbid(unsafe_code)]

use indexmap::IndexMap;
use jllm_base::json::{self, Value};
use jllm_formats::halves::{f16_to_f32, f32_to_f16};
use jllm_formats::safetensors::{DType, SafeTensors};
use jllm_formats::GgmlType;
use crate::gguf_writer::GgufWriter;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

type R<T> = Result<T, String>;
type Obj = IndexMap<String, Value>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outtype {
    F32,
    Q8_0,
    DeqQ8_0,
}

impl Outtype {
    pub fn parse(s: &str) -> R<Outtype> {
        match s.to_lowercase().as_str() {
            "f32" => Ok(Outtype::F32),
            "q8_0" => Ok(Outtype::Q8_0),
            "deq-q8_0" => Ok(Outtype::DeqQ8_0),
            _ => Err(s.to_string()),
        }
    }
}

/// Options of [`convert`]. The last two fields are the Java test hooks (`archOverride`, `dequantRaw`), not CLI flags
/// of their own.
#[derive(Clone, Debug)]
pub struct Options {
    pub outtype: Outtype,
    pub legacy_mla: bool,
    pub fuse_qkv: bool,
    pub fuse_gate_up_exps: bool,
    pub arch_override: Option<String>,
    pub dequant_raw: bool,
}

impl Options {
    #[allow(dead_code)]
    pub fn of(t: Outtype) -> Options {
        Options { outtype: t, legacy_mla: false, fuse_qkv: false, fuse_gate_up_exps: false, arch_override: None, dequant_raw: false }
    }
}

#[derive(Clone)]
struct T {
    data: Vec<f32>,
    shape: Vec<i64>,
}

/// Converts `hf_dir` to `out`; returns the GGUF architecture written.
pub fn convert(hf_dir: &Path, out: &Path, opt: Options) -> R<String> {
    let mut c = HfToGguf::new(hf_dir, opt)?;
    c.run()?;
    c.w.write(out).map_err(|e| format!("{}: {e}", out.display()))?;
    Ok(c.arch)
}

struct HfToGguf {
    hp: Obj,
    raw: Obj,
    data: HashMap<String, Vec<f32>>,
    shapes: HashMap<String, Vec<i64>>,
    bytes: HashMap<String, Vec<u8>>,
    raw_tensors: BTreeMap<String, (GgmlType, Vec<i64>, Vec<u8>)>,
    opt: Options,
    w: GgufWriter,
    out: BTreeMap<String, T>,
    arch: String,
    p: String,
}

fn non_null(v: Option<&Value>) -> bool {
    v.is_some_and(|x| !x.is_null())
}

fn as_map(v: Option<&Value>) -> Option<&Obj> {
    match v {
        Some(Value::Object(m)) => Some(m),
        _ => None,
    }
}

fn as_list(v: Option<&Value>) -> Option<&Vec<Value>> {
    match v {
        Some(Value::Array(a)) => Some(a),
        _ => None,
    }
}

fn num(o: &Obj, key: &str, def: f64) -> f64 {
    match o.get(key) {
        Some(v) => v.as_f64().unwrap_or(def),
        None => def,
    }
}

#[allow(dead_code)]
fn value_num(v: Option<&Value>, def: f64) -> f64 {
    v.and_then(Value::as_f64).unwrap_or(def)
}

impl HfToGguf {
    fn new(dir: &Path, opt: Options) -> R<HfToGguf> {
        let raw = json::parse_object(&std::fs::read_to_string(dir.join("config.json")).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        let mut merged = raw.clone();
        if let Some(tc) = as_map(raw.get("text_config")) {
            for (k, v) in tc {
                merged.insert(k.clone(), v.clone());
            }
        }
        let mut hf = HfToGguf {
            hp: merged,
            raw,
            data: HashMap::new(),
            shapes: HashMap::new(),
            bytes: HashMap::new(),
            raw_tensors: BTreeMap::new(),
            opt,
            w: GgufWriter::new().overwrite_duplicates(),
            out: BTreeMap::new(),
            arch: String::new(),
            p: String::new(),
        };
        let mut files: Vec<_> = std::fs::read_dir(dir)
            .map_err(|e| e.to_string())?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.to_string_lossy().ends_with(".safetensors"))
            .collect();
        files.sort();
        for f in files {
            let st = SafeTensors::open(&f).map_err(|e| format!("{}: {e}", f.display()))?;
            for t in st.tensors().values() {
                hf.shapes.insert(t.name.clone(), t.shape.clone());
                if t.dtype == DType::U8 {
                    hf.bytes.insert(t.name.clone(), t.data.as_slice().to_vec());
                } else {
                    let d = t.to_float_vec().map_err(|e| e.to_string())?;
                    hf.data.insert(t.name.clone(), d);
                }
            }
        }
        Ok(hf)
    }

    // ------------------------------------------------------------------ small helpers

    fn hp_num(&self, key: &str, def: f64) -> f64 {
        match self.hp.get(key) {
            Some(v) => v.as_f64().unwrap_or(def),
            None => def,
        }
    }

    fn has(&self, key: &str) -> bool {
        non_null(self.hp.get(key))
    }

    fn has_raw(&self, key: &str) -> bool {
        non_null(self.raw.get(key))
    }

    fn bool(&self, key: &str) -> bool {
        matches!(self.hp.get(key), Some(Value::Bool(true)))
    }

    fn layers(&self) -> usize {
        self.hp_num("num_hidden_layers", 0.0) as usize
    }

    fn hf_arch(&self) -> String {
        match as_list(self.raw.get("architectures")).and_then(|l| l.first()) {
            Some(Value::Str(s)) => s.clone(),
            Some(v) => json::write(v),
            None => String::new(),
        }
    }

    fn need(&self, ok: bool, msg: &str) -> R<()> {
        if ok {
            Ok(())
        } else {
            Err(format!("llama.cpp's converter cannot express this model: {msg}"))
        }
    }

    fn key(&self, suffix: &str) -> String {
        format!("{}{}", self.p, suffix)
    }

    fn wu32(&mut self, suffix: &str, v: u32) {
        let k = self.key(suffix);
        self.w.u32(&k, v);
    }

    fn wi32s(&mut self, suffix: &str, v: &[i32]) {
        let k = self.key(suffix);
        self.w.i32s(&k, v);
    }

    fn wf32(&mut self, suffix: &str, v: f32) {
        let k = self.key(suffix);
        self.w.f32(&k, v);
    }

    fn wstr(&mut self, suffix: &str, v: &str) {
        let k = self.key(suffix);
        self.w.str(&k, v);
    }

    fn wbool(&mut self, suffix: &str, v: bool) {
        let k = self.key(suffix);
        self.w.bool(&k, v);
    }

    // ------------------------------------------------------------------ driver

    fn run(&mut self) -> R<()> {
        match self.hf_arch().as_str() {
            "LlamaForCausalLM" | "MistralForCausalLM" => self.llama()?,
            "Qwen2ForCausalLM" => self.qwen("qwen2", false)?,
            "Qwen3ForCausalLM" => self.qwen("qwen3", false)?,
            "Qwen3MoeForCausalLM" => self.qwen("qwen3moe", true)?,
            "Gemma2ForCausalLM" => self.gemma(false)?,
            "Gemma3ForCausalLM" | "Gemma3ForConditionalGeneration" => self.gemma(true)?,
            "Phi3ForCausalLM" => self.phi3()?,
            "GlmForCausalLM" => self.chatglm()?,
            "Glm4ForCausalLM" => self.glm4()?,
            "MambaForCausalLM" => self.mamba()?,
            "DeepseekV2ForCausalLM" | "DeepseekV3ForCausalLM" => self.deepseek2()?,
            "GptOssForCausalLM" => self.gpt_oss()?,
            "Llama4ForCausalLM" | "Llama4ForConditionalGeneration" => self.llama4()?,
            "GraniteMoeHybridForCausalLM" => self.granite_hybrid()?,
            "NemotronHForCausalLM" => self.nemotron_h()?,
            "JambaForCausalLM" => self.jamba()?,
            other => return Err(format!("no converter for {other}")),
        }
        self.emit()
    }

    fn begin(&mut self, arch_name: &str) {
        self.arch = arch_name.to_string();
        self.p = format!("{arch_name}.");
        self.w.str("general.architecture", arch_name).str("general.name", "tiny-random");
    }

    // ------------------------------------------------------------------ metadata shared by TextModel.set_gguf_parameters

    fn rope_params(&self) -> Obj {
        let mut rp = Obj::new();
        let src = if self.has("rope_parameters") { self.hp.get("rope_parameters") } else { self.hp.get("rope_scaling") };
        if let Some(m) = as_map(src) {
            for (k, v) in m {
                rp.insert(k.clone(), v.clone());
            }
        }
        if !rp.contains_key("full_attention") && !rp.contains_key("sliding_attention") {
            if non_null(self.hp.get("rope_local_base_freq")) {
                let mut s = Obj::new();
                s.insert("rope_theta".into(), self.hp.get("rope_local_base_freq").unwrap().clone());
                rp.insert("sliding_attention".into(), Value::Object(s));
            }
            if !rp.contains_key("rope_theta") && non_null(self.hp.get("rope_theta")) {
                rp.insert("rope_theta".into(), self.hp.get("rope_theta").unwrap().clone());
            }
            if !rp.contains_key("rope_type") && non_null(rp.get("type")) {
                rp.insert("rope_type".into(), rp.get("type").unwrap().clone());
            }
            if !rp.contains_key("partial_rotary_factor") && non_null(self.hp.get("partial_rotary_factor")) {
                rp.insert("partial_rotary_factor".into(), self.hp.get("partial_rotary_factor").unwrap().clone());
            }
            if !rp.contains_key("original_max_position_embeddings") && non_null(self.hp.get("original_max_position_embeddings")) {
                rp.insert(
                    "original_max_position_embeddings".into(),
                    self.hp.get("original_max_position_embeddings").unwrap().clone(),
                );
            }
        }
        rp
    }

    fn full_rope(&self) -> Obj {
        let rp = self.rope_params();
        match as_map(rp.get("full_attention")) {
            Some(m) => m.clone(),
            None => rp,
        }
    }

    fn text_params(&mut self, attention: bool) -> R<()> {
        let layers = self.layers() as u32;
        self.wu32("block_count", layers);
        if self.has("max_position_embeddings") {
            self.wu32("context_length", self.hp_num("max_position_embeddings", 0.0) as u32);
        }
        let hidden = self.hp_num("hidden_size", 0.0) as u32;
        self.wu32("embedding_length", hidden);
        if self.has("intermediate_size") {
            let v = self.hp_num("intermediate_size", 0.0) as u32;
            self.wu32("feed_forward_length", v);
        }
        if attention {
            let heads = self.hp_num("num_attention_heads", 0.0) as u32;
            self.wu32("attention.head_count", heads);
            if self.has("num_key_value_heads") {
                let kv = self.hp_num("num_key_value_heads", 0.0) as u32;
                self.wu32("attention.head_count_kv", kv);
            }
        }
        let rp = self.full_rope();
        if let Some(Value::Str(t)) = rp.get("rope_type") {
            if non_null(rp.get("factor")) {
                let factor = num(&rp, "factor", 1.0);
                if t == "linear" {
                    self.wstr("rope.scaling.type", "linear");
                    self.wf32("rope.scaling.factor", factor as f32);
                } else if t == "yarn" {
                    self.wstr("rope.scaling.type", "yarn");
                    self.wf32("rope.scaling.factor", factor as f32);
                    let orig = num(&rp, "original_max_position_embeddings", 0.0) as u32;
                    self.wu32("rope.scaling.original_context_length", orig);
                    if let Some(Value::Bool(b)) = rp.get("truncate") {
                        self.wbool("rope.scaling.yarn_truncate", *b);
                    }
                    let af_val = if non_null(rp.get("attention_factor")) { rp.get("attention_factor") } else { rp.get("attn_factor") };
                    if let Some(n) = af_val.and_then(Value::as_f64) {
                        self.wf32("rope.scaling.yarn_attn_factor", n as f32);
                    }
                    if let Some(n) = rp.get("beta_fast").and_then(Value::as_f64) {
                        self.wf32("rope.scaling.yarn_beta_fast", n as f32);
                    }
                    if let Some(n) = rp.get("beta_slow").and_then(Value::as_f64) {
                        self.wf32("rope.scaling.yarn_beta_slow", n as f32);
                    }
                } else if t == "su" || t == "longrope" {
                    self.wstr("rope.scaling.type", "longrope");
                }
            }
        }
        if let Some(n) = rp.get("rope_theta").and_then(Value::as_f64) {
            self.wf32("rope.freq_base", n as f32);
        }
        let rpp = self.rope_params();
        if let Some(s) = as_map(rpp.get("sliding_attention")) {
            if let Some(n) = s.get("rope_theta").and_then(Value::as_f64) {
                self.wf32("rope.freq_base_swa", n as f32);
            }
        }
        if self.has("rms_norm_eps") {
            let eps = self.hp_num("rms_norm_eps", 0.0) as f32;
            self.wf32("attention.layer_norm_rms_epsilon", eps);
        }
        if self.has("num_experts") || self.has("num_local_experts") || self.has("n_routed_experts") {
            let e = self
                .hp_num("num_experts", 0.0)
                .max(self.hp_num("num_local_experts", 0.0).max(self.hp_num("n_routed_experts", 0.0))) as u32;
            self.wu32("expert_count", e);
        }
        if self.has("num_experts_per_tok") {
            let v = self.hp_num("num_experts_per_tok", 0.0) as u32;
            self.wu32("expert_used_count", v);
        }
        if self.has("n_group") {
            let v = self.hp_num("n_group", 0.0) as u32;
            self.wu32("expert_group_count", v);
        }
        if self.has("topk_group") {
            let v = self.hp_num("topk_group", 0.0) as u32;
            self.wu32("expert_group_used_count", v);
        }
        if let Some(Value::Str(sf)) = self.hp.get("scoring_func") {
            let v = if sf == "sigmoid" { 2 } else { 1 };
            self.wu32("expert_gating_func", v);
        }
        if self.has("head_dim") {
            let hd = self.hp_num("head_dim", 0.0) as u32;
            self.wu32("attention.key_length", hd);
            self.wu32("attention.value_length", hd);
        }
        self.w.u32("general.file_type", 1);
        Ok(())
    }

    fn head_dim(&self) -> usize {
        if self.has("head_dim") {
            self.hp_num("head_dim", 0.0) as usize
        } else {
            self.hp_num("hidden_size", 0.0) as usize / self.hp_num("num_attention_heads", 1.0) as usize
        }
    }

    // ------------------------------------------------------------------ families

    fn sorted_names(&self) -> Vec<String> {
        let mut n: Vec<String> = self.data.keys().cloned().collect();
        n.sort();
        n
    }

    fn llama(&mut self) -> R<()> {
        let arch = self.opt.arch_override.clone().unwrap_or_else(|| "llama".to_string());
        self.begin(&arch);
        self.text_params(true)?;
        let vocab = self.hp_num("vocab_size", 0.0) as u32;
        self.wu32("vocab_size", vocab);
        let hd = self.head_dim() as u32;
        self.wu32("rope.dimension_count", hd);
        let heads = self.hp_num("num_attention_heads", 0.0) as usize;
        let kv = if self.has("num_key_value_heads") { self.hp_num("num_key_value_heads", heads as f64) as usize } else { heads };
        let rp = self.full_rope();
        if matches!(rp.get("rope_type"), Some(Value::Str(t)) if t.eq_ignore_ascii_case("llama3")) {
            self.llama3_freqs()?;
        }
        let names = self.sorted_names();
        for name in names {
            if name == "model.embed_tokens.weight" {
                self.put_hf("token_embd.weight", &name)?;
            } else if name == "model.norm.weight" {
                self.put_hf("output_norm.weight", &name)?;
            } else if name == "lm_head.weight" {
                if !self.bool("tie_word_embeddings") {
                    self.put_hf("output.weight", &name)?;
                }
            } else if let Some((l, s)) = parse_layer(&name) {
                let b = format!("blk.{l}.");
                let d0 = self.data.get(&name).cloned().ok_or_else(|| format!("no data for {name}"))?;
                let sh = self.shapes.get(&name).cloned().ok_or_else(|| format!("no shape for {name}"))?;
                let d = if s == "self_attn.q_proj.weight" || s == "self_attn.q_proj.bias" {
                    permute(&d0, sh[0] as usize, if sh.len() > 1 { sh[1] as usize } else { 1 }, heads)
                } else if s == "self_attn.k_proj.weight" || s == "self_attn.k_proj.bias" {
                    permute(&d0, sh[0] as usize, if sh.len() > 1 { sh[1] as usize } else { 1 }, kv)
                } else {
                    d0
                };
                let g = Self::attn_or_mlp(s)?;
                self.put(&format!("{b}{g}"), d, sh)?;
            } else {
                return Err(format!("unmapped tensor {name}"));
            }
        }
        self.vocab()
    }

    fn attn_or_mlp(s: &str) -> R<String> {
        Ok(match s {
            "input_layernorm.weight" => "attn_norm.weight",
            "post_attention_layernorm.weight" => "ffn_norm.weight",
            "self_attn.q_norm.weight" => "attn_q_norm.weight",
            "self_attn.k_norm.weight" => "attn_k_norm.weight",
            "self_attn.q_proj.weight" => "attn_q.weight",
            "self_attn.k_proj.weight" => "attn_k.weight",
            "self_attn.v_proj.weight" => "attn_v.weight",
            "self_attn.q_proj.bias" => "attn_q.bias",
            "self_attn.k_proj.bias" => "attn_k.bias",
            "self_attn.v_proj.bias" => "attn_v.bias",
            "self_attn.o_proj.weight" => "attn_output.weight",
            "self_attn.o_proj.bias" => "attn_output.bias",
            "self_attn.qkv_proj.weight" => "attn_qkv.weight",
            "mlp.gate_proj.weight" => "ffn_gate.weight",
            "mlp.up_proj.weight" => "ffn_up.weight",
            "mlp.gate_up_proj.weight" => "ffn_up.weight",
            "mlp.down_proj.weight" => "ffn_down.weight",
            "mlp.gate.weight" => "ffn_gate_inp.weight",
            other => return Err(format!("unmapped layer tensor {other}")),
        }
        .to_string())
    }

    fn qwen(&mut self, arch_name: &str, moe: bool) -> R<()> {
        self.begin(arch_name);
        self.text_params(true)?;
        if moe {
            let sparse_ok = self.hp_num("decoder_sparse_step", 1.0) == 1.0
                && !matches!(self.hp.get("mlp_only_layers"), Some(Value::Array(l)) if !l.is_empty());
            self.need(sparse_ok, "llama.cpp's qwen3moe has an expert block in every layer (decoder_sparse_step 1, no mlp_only_layers)")?;
            let v = self.hp_num("moe_intermediate_size", 0.0) as u32;
            self.wu32("expert_feed_forward_length", v);
        }
        let names = self.sorted_names();
        for name in names {
            if name == "model.embed_tokens.weight" {
                self.put_hf("token_embd.weight", &name)?;
            } else if name == "model.norm.weight" {
                self.put_hf("output_norm.weight", &name)?;
            } else if name == "lm_head.weight" {
                if !self.bool("tie_word_embeddings") {
                    self.put_hf("output.weight", &name)?;
                }
            } else if let Some((l, s)) = parse_layer(&name) {
                if s.starts_with("mlp.experts.") {
                    continue;
                }
                let g = Self::attn_or_mlp(s)?;
                self.put_hf(&format!("blk.{l}.{g}"), &name)?;
            } else {
                return Err(format!("unmapped tensor {name}"));
            }
        }
        if moe {
            let layers = self.layers();
            self.merge_experts(layers)?;
        }
        self.vocab()
    }

    fn expert_count(&self) -> usize {
        self.hp_num("num_experts", 0.0)
            .max(self.hp_num("num_local_experts", 0.0).max(self.hp_num("n_routed_experts", 0.0))) as usize
    }

    fn merge_experts(&mut self, blocks: usize) -> R<()> {
        let e = self.expert_count();
        for l in 0..blocks {
            if !self.data.contains_key(&format!("model.layers.{l}.mlp.experts.0.gate_proj.weight")) {
                continue;
            }
            for (part, out_name) in [
                ("down_proj", "ffn_down_exps"),
                ("gate_proj", "ffn_gate_exps"),
                ("up_proj", "ffn_up_exps"),
            ] {
                let first = format!("model.layers.{l}.mlp.experts.0.{part}.weight");
                let sh = self.shapes.get(&first).cloned().ok_or_else(|| format!("no shape for {first}"))?;
                let per = (sh[0] * sh[1]) as usize;
                let mut all = Vec::with_capacity(e * per);
                for x in 0..e {
                    let key = format!("model.layers.{l}.mlp.experts.{x}.{part}.weight");
                    let one = self.data.get(&key).ok_or_else(|| format!("no data for {key}"))?;
                    all.extend_from_slice(one);
                }
                self.put(&format!("blk.{l}.{out_name}.weight"), all, vec![e as i64, sh[0], sh[1]])?;
            }
        }
        if self.opt.fuse_gate_up_exps {
            for l in 0..blocks {
                let gk = format!("blk.{l}.ffn_gate_exps.weight");
                let uk = format!("blk.{l}.ffn_up_exps.weight");
                let g = self.out.remove(&gk);
                let u = self.out.remove(&uk);
                let Some(g) = g else { continue };
                let Some(u) = u else { continue };
                let per = g.data.len() / g.shape[0] as usize;
                let mut fused = vec![0f32; 2 * g.data.len()];
                for x in 0..g.shape[0] as usize {
                    fused[2 * x * per..(2 * x + 1) * per].copy_from_slice(&g.data[x * per..(x + 1) * per]);
                    fused[(2 * x + 1) * per..(2 * x + 2) * per].copy_from_slice(&u.data[x * per..(x + 1) * per]);
                }
                let shape = vec![g.shape[0], 2 * g.shape[1], g.shape[2]];
                self.put(&format!("blk.{l}.ffn_gate_up_exps.weight"), fused, shape)?;
            }
        }
        Ok(())
    }

    fn gemma(&mut self, g3: bool) -> R<()> {
        self.begin(if g3 { "gemma3" } else { "gemma2" });
        let ctx = self.hp_num("max_position_embeddings", if g3 { 131072.0 } else { 0.0 }) as u32;
        self.wu32("context_length", ctx);
        let hidden = self.hp_num("hidden_size", 0.0) as u32;
        self.wu32("embedding_length", hidden);
        let layers = self.layers() as u32;
        self.wu32("block_count", layers);
        let ff = self.hp_num("intermediate_size", 0.0) as u32;
        self.wu32("feed_forward_length", ff);
        let heads_def = if g3 { 8.0 } else { 0.0 };
        let heads = self.hp_num("num_attention_heads", heads_def) as u32;
        self.wu32("attention.head_count", heads);
        let kv_def = if g3 { 4.0 } else { self.hp_num("num_attention_heads", 0.0) };
        let kv = self.hp_num("num_key_value_heads", kv_def) as u32;
        self.wu32("attention.head_count_kv", kv);
        let eps = self.hp_num("rms_norm_eps", 1e-6) as f32;
        self.wf32("attention.layer_norm_rms_epsilon", eps);
        let hd_def = if g3 { 256.0 } else { 0.0 };
        let hd = self.hp_num("head_dim", hd_def) as u32;
        self.wu32("attention.key_length", hd);
        self.wu32("attention.value_length", hd);
        self.w.u32("general.file_type", 1);
        if g3 {
            let rp = self.rope_params();
            let full = self.full_rope();
            let theta = num(&full, "rope_theta", 1_000_000.0) as f32;
            self.wf32("rope.freq_base", theta);
            if non_null(self.hp.get("attn_logit_softcapping")) {
                return Err("attn_logit_softcapping is removed in Gemma 3".into());
            }
            if let Some(n) = self.hp.get("final_logit_softcapping").and_then(Value::as_f64) {
                if n != 0.0 {
                    self.wf32("final_logit_softcapping", n as f32);
                }
            }
            if self.hp_num("sliding_window_pattern", -1.0) != 1.0 {
                let sw = self.hp_num("sliding_window", 0.0) as u32;
                self.wu32("attention.sliding_window", sw);
            }
            if matches!(full.get("rope_type"), Some(Value::Str(t)) if t == "linear") && non_null(full.get("factor")) {
                self.wstr("rope.scaling.type", "linear");
                let f = num(&full, "factor", 1.0) as f32;
                self.wf32("rope.scaling.factor", f);
            }
            if let Some(s) = as_map(rp.get("sliding_attention")) {
                if let Some(n) = s.get("rope_theta").and_then(Value::as_f64) {
                    self.wf32("rope.freq_base_swa", n as f32);
                }
            }
        } else {
            let a = self.hp_num("attn_logit_softcapping", 0.0) as f32;
            self.wf32("attn_logit_softcapping", a);
            let f = self.hp_num("final_logit_softcapping", 0.0) as f32;
            self.wf32("final_logit_softcapping", f);
            let sw = self.hp_num("sliding_window", 0.0) as u32;
            self.wu32("attention.sliding_window", sw);
        }
        let has_text_config = self.hp.contains_key("text_config") || self.raw.contains_key("text_config");
        let names = self.sorted_names();
        for name0 in names {
            let mut name = name0.clone();
            if let Some(rest) = name0.strip_prefix("language_model.") {
                name = rest.to_string();
            } else if name0.starts_with("vision_tower.") || name0.starts_with("multi_modal_projector.") {
                continue;
            }
            if name == "lm_head.weight" {
                continue;
            }
            let mut d = self.data.get(&name0).cloned();
            let sh = self.shapes.get(&name0).cloned();
            if name.ends_with("norm.weight") {
                if let Some(dv) = d.as_mut() {
                    for x in dv.iter_mut() {
                        *x += 1f32;
                    }
                }
            }
            if name == "model.embed_tokens.weight" {
                self.put("token_embd.weight", d.ok_or("embed data")?, sh.ok_or("embed shape")?)?;
            } else if name == "model.norm.weight" {
                self.put("output_norm.weight", d.ok_or("norm data")?, sh.ok_or("norm shape")?)?;
            } else if let Some((l, s)) = parse_layer(&name) {
                let g = match s {
                    "post_attention_layernorm.weight" => "post_attention_norm.weight".to_string(),
                    "pre_feedforward_layernorm.weight" => "ffn_norm.weight".to_string(),
                    "post_feedforward_layernorm.weight" => "post_ffw_norm.weight".to_string(),
                    _ => Self::attn_or_mlp(s)?,
                };
                self.put(&format!("blk.{l}.{g}"), d.ok_or("layer data")?, sh.ok_or("layer shape")?)?;
            } else {
                return Err(format!("unmapped tensor {name0}{}", if has_text_config { "language_model." } else { "" }));
            }
        }
        self.vocab()
    }

    fn float_list_from(&self, v: Option<&Value>) -> R<Vec<f32>> {
        let list = as_list(v).ok_or_else(|| "expected a list".to_string())?;
        let mut f = Vec::with_capacity(list.len());
        for x in list {
            f.push(x.as_f64().unwrap_or(0.0) as f32);
        }
        Ok(f)
    }

    fn phi3(&mut self) -> R<()> {
        self.begin("phi3");
        let embd = self.hp_num("hidden_size", 0.0) as usize;
        let heads = self.hp_num("num_attention_heads", 0.0) as usize;
        let rp = self.full_rope();
        let orig = num(&rp, "original_max_position_embeddings", 0.0) as usize;
        let max_pos = self.hp_num("max_position_embeddings", 0.0) as u32;
        let rot = num(&rp, "partial_rotary_factor", 1.0);
        let rope_dims = ((rot * embd as f64) as usize) / heads;
        self.wu32("context_length", max_pos);
        let orig_u = orig as u32;
        self.wu32("rope.scaling.original_context_length", orig_u);
        let embd_u = embd as u32;
        self.wu32("embedding_length", embd_u);
        let ff = self.hp_num("intermediate_size", 0.0) as u32;
        self.wu32("feed_forward_length", ff);
        let layers = self.layers() as u32;
        self.wu32("block_count", layers);
        self.wu32("attention.head_count", heads as u32);
        let kv = self.hp_num("num_key_value_heads", heads as f64) as u32;
        self.wu32("attention.head_count_kv", kv);
        let eps = self.hp_num("rms_norm_eps", 1e-5) as f32;
        self.wf32("attention.layer_norm_rms_epsilon", eps);
        self.wu32("rope.dimension_count", rope_dims as u32);
        let theta = num(&rp, "rope_theta", 10000.0) as f32;
        self.wf32("rope.freq_base", theta);
        self.w.u32("general.file_type", 1);
        let sw = if self.has("sliding_window") { self.hp_num("sliding_window", 0.0) as u32 } else { 0 };
        self.wu32("attention.sliding_window", sw);
        let lf = as_list(rp.get("long_factor"));
        if let Some(lf) = lf {
            if !lf.is_empty() {
                let scale = max_pos as f64 / orig as f64;
                let rtype = match rp.get("rope_type") {
                    Some(Value::Str(s)) => s.to_lowercase(),
                    Some(v) => json::write(v).to_lowercase(),
                    None => "null".to_string(),
                };
                let attn = if scale > 1.0 {
                    if rtype == "yarn" { 0.1 * scale.ln() + 1.0 } else { (1.0 + scale.ln() / (orig as f64).ln()).sqrt() }
                } else {
                    1.0
                };
                self.wf32("rope.scaling.attn_factor", attn as f32);
                self.need(lf.len() == rope_dims / 2, "rope factor count")?;
                let lf = self.float_list_from(rp.get("long_factor"))?;
                let n = lf.len() as i64;
                self.put("rope_factors_long.weight", lf, vec![n])?;
                let sf = self.float_list_from(rp.get("short_factor"))?;
                self.put("rope_factors_short.weight", sf, vec![n])?;
            }
        }
        let names = self.sorted_names();
        for name in names {
            if name == "model.embed_tokens.weight" {
                self.put_hf("token_embd.weight", &name)?;
            } else if name == "model.norm.weight" {
                self.put_hf("output_norm.weight", &name)?;
            } else if name == "lm_head.weight" {
                if !self.bool("tie_word_embeddings") {
                    self.put_hf("output.weight", &name)?;
                }
            } else if let Some((l, s)) = parse_layer(&name) {
                let g = Self::attn_or_mlp(s)?;
                self.put_hf(&format!("blk.{l}.{g}"), &name)?;
            } else {
                return Err(format!("unmapped tensor {name}"));
            }
        }
        self.vocab()
    }

    fn chatglm(&mut self) -> R<()> {
        self.begin("chatglm");
        let embd = self.hp_num("hidden_size", 0.0) as usize;
        let heads = self.hp_num("num_attention_heads", 0.0) as usize;
        self.need(!self.has("head_dim") || self.hp_num("head_dim", 0.0) as usize == embd / heads,
            "chatglm has no key_length: head_dim must be hidden_size / num_attention_heads")?;
        let ctx = if self.has("seq_length") { self.hp_num("seq_length", 0.0) as u32 } else { embd as u32 };
        self.wu32("context_length", ctx);
        self.wu32("embedding_length", embd as u32);
        let ff = self.hp_num("intermediate_size", 4.0 * embd as f64) as u32;
        self.wu32("feed_forward_length", ff);
        self.wu32("block_count", self.layers() as u32);
        self.wu32("attention.head_count", heads as u32);
        let kv = self.hp_num("num_key_value_heads", heads as f64) as u32;
        self.wu32("attention.head_count_kv", kv);
        let eps = self.hp_num("layernorm_epsilon", 1e-5) as f32;
        self.wf32("attention.layer_norm_rms_epsilon", eps);
        self.w.u32("general.file_type", 1);
        let rp = self.rope_params();
        let prf = num(&rp, "partial_rotary_factor", 0.5);
        let rd = (((embd / heads) as f64) * prf) as u32;
        self.wu32("rope.dimension_count", rd);
        self.w.bool("tokenizer.ggml.add_bos_token", false);
        let base = 10000.0 * if self.has("rope_ratio") { self.hp_num("rope_ratio", 1.0) } else { 1.0 };
        self.wf32("rope.freq_base", base as f32);
        let names = self.sorted_names();
        for name in names {
            if name == "model.embed_tokens.weight" {
                self.put_hf("token_embd.weight", &name)?;
            } else if name == "model.norm.weight" {
                self.put_hf("output_norm.weight", &name)?;
            } else if name == "lm_head.weight" {
                if !self.bool("tie_word_embeddings") {
                    self.put_hf("output.weight", &name)?;
                }
            } else if let Some((l, s)) = parse_layer(&name) {
                let g = Self::attn_or_mlp(s)?;
                self.put_hf(&format!("blk.{l}.{g}"), &name)?;
            } else {
                return Err(format!("unmapped tensor {name}"));
            }
        }
        self.vocab()
    }

    fn glm4(&mut self) -> R<()> {
        self.begin("glm4");
        self.text_params(true)?;
        let rp = self.rope_params();
        let hd = self.head_dim() as f64;
        let rd = (hd * num(&rp, "partial_rotary_factor", 0.5)) as u32;
        self.wu32("rope.dimension_count", rd);
        let names = self.sorted_names();
        for name in names {
            if name == "model.embed_tokens.weight" {
                self.put_hf("token_embd.weight", &name)?;
            } else if name == "model.norm.weight" {
                self.put_hf("output_norm.weight", &name)?;
            } else if name == "lm_head.weight" {
                if !self.bool("tie_word_embeddings") {
                    self.put_hf("output.weight", &name)?;
                }
            } else if let Some((l, s)) = parse_layer(&name) {
                let g = match s {
                    "post_self_attn_layernorm.weight" => "post_attention_norm.weight".to_string(),
                    "post_mlp_layernorm.weight" => "post_ffw_norm.weight".to_string(),
                    _ => Self::attn_or_mlp(s)?,
                };
                self.put_hf(&format!("blk.{l}.{g}"), &name)?;
            } else {
                return Err(format!("unmapped tensor {name}"));
            }
        }
        self.vocab()
    }

    fn mamba(&mut self) -> R<()> {
        self.begin("mamba");
        let d_model = self.hp_num("hidden_size", 0.0) as usize;
        let d_inner = if self.has("intermediate_size") { self.hp_num("intermediate_size", 0.0) as usize } else { 2 * d_model };
        self.need(d_inner == 2 * d_model, "llama.cpp supports an expansion factor of 2 only")?;
        let d_conv = if self.has("conv_kernel") { self.hp_num("conv_kernel", 4.0) as u32 } else { 4 };
        let d_state = if self.has("state_size") { self.hp_num("state_size", 16.0) as u32 } else { 16 };
        let dt_rank = match self.hp.get("time_step_rank") {
            Some(v) => v.as_f64().unwrap_or((d_model as f64 / 16.0).ceil()) as u32,
            None => d_model.div_ceil(16) as u32,
        };
        self.wu32("context_length", 1 << 20);
        self.wu32("embedding_length", d_model as u32);
        self.wu32("feed_forward_length", 0);
        self.wu32("attention.head_count", 0);
        self.wu32("block_count", self.layers() as u32);
        self.wu32("ssm.conv_kernel", d_conv);
        self.wu32("ssm.inner_size", d_inner as u32);
        self.wu32("ssm.state_size", d_state);
        self.wu32("ssm.time_step_rank", dt_rank);
        let eps = self.hp_num("layer_norm_epsilon", 1e-5) as f32;
        self.wf32("attention.layer_norm_rms_epsilon", eps);
        self.wbool("ssm.dt_b_c_rms", false);
        self.w.u32("general.file_type", 1);
        let embd = self.data.get("backbone.embeddings.weight").cloned().ok_or("no backbone.embeddings.weight")?;
        let names = self.sorted_names();
        for name in names {
            let d = self.data.get(&name).cloned().ok_or_else(|| format!("no data for {name}"))?;
            let sh = self.shapes.get(&name).cloned().ok_or_else(|| format!("no shape for {name}"))?;
            if name == "backbone.embeddings.weight" {
                self.put("token_embd.weight", d, sh)?;
            } else if name == "backbone.norm_f.weight" {
                self.put("output_norm.weight", d, sh)?;
            } else if name == "lm_head.weight" {
                if d != embd {
                    self.put("output.weight", d, sh)?;
                }
            } else if let Some((l, s)) = parse_backbone_layer(&name) {
                let b = format!("blk.{l}.");
                match s {
                    "norm.weight" => self.put(&format!("{b}attn_norm.weight"), d, sh)?,
                    "mixer.in_proj.weight" => self.put(&format!("{b}ssm_in.weight"), d, sh)?,
                    "mixer.conv1d.weight" => self.put(&format!("{b}ssm_conv1d.weight"), d, vec![sh[0], sh[2]])?,
                    "mixer.conv1d.bias" => self.put(&format!("{b}ssm_conv1d.bias"), d, sh)?,
                    "mixer.x_proj.weight" => self.put(&format!("{b}ssm_x.weight"), d, sh)?,
                    "mixer.dt_proj.weight" => self.put(&format!("{b}ssm_dt.weight"), d, sh)?,
                    "mixer.dt_proj.bias" => self.put(&format!("{b}ssm_dt.bias"), d, sh)?,
                    "mixer.A_log" => {
                        let a: Vec<f32> = d.iter().map(|&x| -(x as f64).exp() as f32).collect();
                        self.put(&format!("{b}ssm_a"), a, sh)?;
                    }
                    "mixer.D" => self.put(&format!("{b}ssm_d"), d, sh)?,
                    "mixer.out_proj.weight" => self.put(&format!("{b}ssm_out.weight"), d, sh)?,
                    _ => return Err(format!("unmapped tensor {name}")),
                }
            } else {
                return Err(format!("unmapped tensor {name}"));
            }
        }
        self.vocab()
    }

    fn deepseek2(&mut self) -> R<()> {
        self.begin("deepseek2");
        let kvl = self.hp_num("kv_lora_rank", 512.0) as usize;
        let rope = self.hp_num("qk_rope_head_dim", 0.0) as u32;
        let nope = self.hp_num("qk_nope_head_dim", 0.0) as usize;
        let v_dim = self.hp_num("v_head_dim", 0.0) as usize;
        let heads = self.hp_num("num_attention_heads", 0.0) as usize;
        let rs = self.full_rope();
        if matches!(rs.get("rope_type"), Some(Value::Str(t)) if t == "yarn") {
            let ok = match (rs.get("mscale").and_then(Value::as_f64), rs.get("mscale_all_dim").and_then(Value::as_f64)) {
                (Some(ms), Some(ma)) => ms == ma,
                _ => true,
            };
            self.need(ok, "the GGUF keeps only mscale_all_dim, so mscale must equal it")?;
        }
        let saved = self.hp.clone();
        let legacy = self.opt.legacy_mla;
        self.hp.insert("num_key_value_heads".into(), Value::Long(if legacy { heads as i64 } else { 1 }));
        if !self.hp.contains_key("rms_norm_eps") {
            self.hp.insert("rms_norm_eps".into(), Value::Double(1e-6));
        }
        self.text_params(true)?;
        self.hp = saved;
        let has_moe = non_null(self.hp.get("n_routed_experts"));
        let lead = match self.hp.get("first_k_dense_replace") {
            Some(v) if v.as_f64().is_some() => v.as_f64().unwrap() as u32,
            _ => if has_moe { 0 } else { self.layers() as u32 },
        };
        self.wu32("leading_dense_block_count", lead);
        let vocab = self.hp_num("vocab_size", 0.0) as u32;
        self.wu32("vocab_size", vocab);
        if let Some(n) = self.hp.get("q_lora_rank").and_then(Value::as_i64) {
            self.wu32("attention.q_lora_rank", n as u32);
        }
        self.wu32("attention.kv_lora_rank", kvl as u32);
        if legacy {
            self.wu32("attention.key_length", (nope + rope as usize) as u32);
            self.wu32("attention.value_length", v_dim as u32);
        } else {
            self.wu32("attention.key_length", (kvl + rope as usize) as u32);
            self.wu32("attention.value_length", kvl as u32);
            self.wu32("attention.key_length_mla", (nope + rope as usize) as u32);
            self.wu32("attention.value_length_mla", v_dim as u32);
        }
        let e_ff = if self.has("moe_intermediate_size") {
            self.hp_num("moe_intermediate_size", 0.0)
        } else {
            self.hp_num("intermediate_size", 0.0)
        } as u32;
        self.wu32("expert_feed_forward_length", e_ff);
        let shared = self.hp_num("n_shared_experts", 0.0) as u32;
        self.wu32("expert_shared_count", shared);
        if let Some(n) = self.hp.get("routed_scaling_factor").and_then(Value::as_f64) {
            self.wf32("expert_weights_scale", n as f32);
        }
        if self.bool("norm_topk_prob") {
            self.wbool("expert_weights_norm", true);
        }
        self.wu32("rope.dimension_count", rope);
        if let Some(ma) = rs.get("mscale_all_dim").and_then(Value::as_f64) {
            self.wf32("rope.scaling.yarn_log_multiplier", (0.1 * ma) as f32);
        }
        let blocks = self.layers();
        let names = self.sorted_names();
        for name in names {
            if let Some((l, _)) = parse_layer(&name) {
                if l >= blocks {
                    continue;
                }
            }
            let d = self.data.get(&name).cloned();
            let sh = self.shapes.get(&name).cloned();
            if name == "model.embed_tokens.weight" {
                self.put("token_embd.weight", d.ok_or("embed")?, sh.ok_or("embed shape")?)?;
            } else if name == "model.norm.weight" {
                self.put("output_norm.weight", d.ok_or("norm")?, sh.ok_or("norm shape")?)?;
            } else if name == "lm_head.weight" {
                if !self.bool("tie_word_embeddings") {
                    self.put("output.weight", d.ok_or("head")?, sh.ok_or("head shape")?)?;
                }
            } else if let Some((l, s)) = parse_layer(&name) {
                let b = format!("blk.{l}.");
                if s.starts_with("mlp.experts.") {
                    continue;
                }
                let d = d.ok_or("layer data")?;
                let sh = sh.ok_or("layer shape")?;
                if s == "self_attn.kv_b_proj.weight" {
                    if legacy {
                        self.put(&format!("{b}attn_kv_b.weight"), d, sh)?;
                    } else {
                        let kvlen = sh[1] as usize;
                        let block = v_dim + nope;
                        let mut kb = vec![0f32; heads * kvlen * nope];
                        let mut vb = vec![0f32; heads * v_dim * kvlen];
                        for h in 0..heads {
                            for r in 0..nope {
                                for j in 0..kvlen {
                                    kb[(h * kvlen + j) * nope + r] = d[(h * block + r) * kvlen + j];
                                }
                            }
                            for r in 0..v_dim {
                                let src = (h * block + nope + r) * kvlen;
                                let dst = (h * v_dim + r) * kvlen;
                                vb[dst..dst + kvlen].copy_from_slice(&d[src..src + kvlen]);
                            }
                        }
                        self.put(&format!("{b}attn_k_b.weight"), kb, vec![heads as i64, kvlen as i64, nope as i64])?;
                        self.put(&format!("{b}attn_v_b.weight"), vb, vec![heads as i64, v_dim as i64, kvlen as i64])?;
                    }
                    continue;
                }
                let g = match s {
                    "self_attn.q_a_proj.weight" => "attn_q_a.weight".to_string(),
                    "self_attn.q_a_layernorm.weight" => "attn_q_a_norm.weight".to_string(),
                    "self_attn.q_b_proj.weight" => "attn_q_b.weight".to_string(),
                    "self_attn.kv_a_proj_with_mqa.weight" => "attn_kv_a_mqa.weight".to_string(),
                    "self_attn.kv_a_layernorm.weight" => "attn_kv_a_norm.weight".to_string(),
                    "mlp.gate.e_score_correction_bias" => "exp_probs_b.bias".to_string(),
                    "mlp.shared_experts.gate_proj.weight" => "ffn_gate_shexp.weight".to_string(),
                    "mlp.shared_experts.up_proj.weight" => "ffn_up_shexp.weight".to_string(),
                    "mlp.shared_experts.down_proj.weight" => "ffn_down_shexp.weight".to_string(),
                    _ => Self::attn_or_mlp(s)?,
                };
                self.put(&format!("{b}{g}"), d, sh)?;
            } else {
                return Err(format!("unmapped tensor {name}"));
            }
        }
        self.merge_experts(blocks)?;
        self.vocab()
    }

    // ------------------------------------------------------------------ gpt-oss, Llama 4

    fn layer_types(&self) -> Option<&Vec<Value>> {
        as_list(self.hp.get("layer_types"))
    }

    fn mxfp4(&mut self, gguf: &str, hf: &str, start: usize, step: usize) -> R<()> {
        let blocks = self.bytes.get(&format!("{hf}_blocks")).ok_or_else(|| format!("no {hf}_blocks"))?.clone();
        let scales = self.bytes.get(&format!("{hf}_scales")).ok_or_else(|| format!("no {hf}_scales"))?.clone();
        let sh = self.shapes.get(&format!("{hf}_blocks")).ok_or_else(|| format!("no shape {hf}_blocks"))?.clone();
        let e = sh[0] as usize;
        let rows = sh[1] as usize;
        let nb = sh[2] as usize;
        let n = rows / step;
        let mut o = vec![0u8; e * n * nb * 17];
        let mut k = 0usize;
        for x in 0..e {
            for r in 0..n {
                let row = start + r * step;
                for b in 0..nb {
                    let idx = (x * rows + row) * nb + b;
                    o[k] = scales[idx];
                    k += 1;
                    for j in 0..16 {
                        let lo = nib(&blocks, idx * 16, j);
                        let hi = nib(&blocks, idx * 16, j + 16);
                        o[k] = (lo | (hi << 4)) as u8;
                        k += 1;
                    }
                }
            }
        }
        self.raw_tensors.insert(gguf.to_string(), (GgmlType::MXFP4, vec![32 * nb as i64, n as i64, e as i64], o));
        Ok(())
    }

    fn gpt_oss(&mut self) -> R<()> {
        self.begin("gpt-oss");
        self.need(
            self.hp_num("swiglu_limit", 7.0) == 7.0 && self.hp_num("swiglu_alpha", 1.702) == 1.702,
            "llama.cpp's graph hard-codes swiglu_limit 7.0 and alpha 1.702",
        )?;
        let types = self.layer_types().cloned();
        for l in 0..self.layers() {
            if let Some(ts) = &types {
                if l < ts.len() {
                    let want = if l % 2 == 0 { "sliding_attention" } else { "full_attention" };
                    let got = match &ts[l] {
                        Value::Str(s) => s.clone(),
                        v => json::write(v),
                    };
                    self.need(got == want, "llama.cpp windows the even layers (load_swa_pattern 2)")?;
                }
            }
        }
        self.text_params(true)?;
        let sw = self.hp_num("sliding_window", 0.0) as u32;
        self.wu32("attention.sliding_window", sw);
        let ff = self.hp_num("intermediate_size", 0.0) as u32;
        self.wu32("expert_feed_forward_length", ff);
        let e = self.hp_num("num_local_experts", 0.0) as usize;
        let m = self.hp_num("intermediate_size", 0.0) as usize;
        let d_dim = self.hp_num("hidden_size", 0.0) as usize;
        let names = self.sorted_names();
        for name in names {
            let v = self.data.get(&name).cloned().ok_or_else(|| format!("no data for {name}"))?;
            let sh = self.shapes.get(&name).cloned().ok_or_else(|| format!("no shape for {name}"))?;
            if name == "model.embed_tokens.weight" {
                self.put_hf("token_embd.weight", &name)?;
            } else if name == "model.norm.weight" {
                self.put_hf("output_norm.weight", &name)?;
            } else if name == "lm_head.weight" {
                self.put_hf("output.weight", &name)?;
            } else if let Some((l, s)) = parse_layer(&name) {
                let b = format!("blk.{l}.");
                match s {
                    "post_attention_layernorm.weight" => self.put(&format!("{b}post_attention_norm.weight"), v, sh)?,
                    "self_attn.sinks" => self.put(&format!("{b}attn_sinks.weight"), v, sh)?,
                    "mlp.router.weight" => self.put(&format!("{b}ffn_gate_inp.weight"), v, sh)?,
                    "mlp.router.bias" => self.put(&format!("{b}ffn_gate_inp.bias"), v, sh)?,
                    "mlp.experts.gate_up_proj_bias" => {
                        self.put(&format!("{b}ffn_gate_exps.bias"), pick_rows(&v, e, 2 * m, 1, 0, 2, m), vec![e as i64, m as i64])?;
                        self.put(&format!("{b}ffn_up_exps.bias"), pick_rows(&v, e, 2 * m, 1, 1, 2, m), vec![e as i64, m as i64])?;
                    }
                    "mlp.experts.down_proj_bias" => self.put(&format!("{b}ffn_down_exps.bias"), v, sh)?,
                    "mlp.experts.gate_up_proj" => {
                        let t = transpose_each(&v, e, d_dim, 2 * m);
                        self.put(
                            &format!("{b}ffn_gate_exps.weight"),
                            pick_rows(&t, e, 2 * m, d_dim, 0, 2, m),
                            vec![e as i64, m as i64, d_dim as i64],
                        )?;
                        self.put(
                            &format!("{b}ffn_up_exps.weight"),
                            pick_rows(&t, e, 2 * m, d_dim, 1, 2, m),
                            vec![e as i64, m as i64, d_dim as i64],
                        )?;
                    }
                    "mlp.experts.down_proj" => {
                        let t = transpose_each(&v, e, m, d_dim);
                        self.put(&format!("{b}ffn_down_exps.weight"), t, vec![e as i64, d_dim as i64, m as i64])?;
                    }
                    _ => {
                        let g = Self::attn_or_mlp(s)?;
                        self.put(&format!("{b}{g}"), v, sh)?;
                    }
                }
            } else {
                return Err(format!("unmapped tensor {name}"));
            }
        }
        let bkeys: BTreeSet<String> = self.bytes.keys().cloned().collect();
        for name in bkeys {
            let Some((l, rest)) = parse_layer(&name) else { continue };
            if !name.ends_with("_blocks") {
                continue;
            }
            let b = format!("blk.{l}.");
            let hf = name.strip_suffix("_blocks").unwrap();
            if hf.ends_with("mlp.experts.gate_up_proj") {
                self.mxfp4(&format!("{b}ffn_gate_exps.weight"), hf, 0, 2)?;
                self.mxfp4(&format!("{b}ffn_up_exps.weight"), hf, 1, 2)?;
            } else if hf.ends_with("mlp.experts.down_proj") {
                self.mxfp4(&format!("{b}ffn_down_exps.weight"), hf, 0, 1)?;
            } else {
                let _ = rest;
                return Err(format!("unmapped tensor {name}"));
            }
        }
        self.vocab()
    }

    fn llama3_freqs(&mut self) -> R<()> {
        let rp = self.full_rope();
        if !matches!(rp.get("rope_type"), Some(Value::Str(t)) if t.eq_ignore_ascii_case("llama3")) {
            return Ok(());
        }
        let base = num(&rp, "rope_theta", 10000.0);
        let dim = self.head_dim();
        let factor = num(&rp, "factor", 8.0);
        let low = num(&rp, "low_freq_factor", 1.0);
        let high = num(&rp, "high_freq_factor", 4.0);
        let old = num(&rp, "original_max_position_embeddings", 8192.0);
        let mut f = vec![0f32; dim / 2];
        for i in 0..f.len() {
            let freq = 1.0 / base.powf((2.0 * i as f64) / dim as f64);
            let wavelen = 2.0 * std::f64::consts::PI / freq;
            if wavelen < old / high {
                f[i] = 1.0;
            } else if wavelen > old / low {
                f[i] = factor as f32;
            } else {
                let smooth = (old / wavelen - low) / (high - low);
                f[i] = (1.0 / ((1.0 - smooth) / factor + smooth)) as f32;
            }
        }
        let n = f.len() as i64;
        self.put("rope_freqs.weight", f, vec![n])?;
        Ok(())
    }

    fn llama4(&mut self) -> R<()> {
        self.begin("llama4");
        let n = self.layers();
        let e = self.hp_num("num_local_experts", 0.0) as usize;
        self.need(
            self.hp_num("attention_chunk_size", 8192.0) == 8192.0
                && self.hp_num("floor_scale", 8192.0) == 8192.0
                && self.hp_num("attn_scale", 0.1) == 0.1
                && !matches!(self.hp.get("attn_temperature_tuning"), Some(Value::Bool(false))),
            "llama.cpp hard-codes attention_chunk_size 8192, floor_scale 8192, attn_scale 0.1 and the temperature tuning",
        )?;
        let qk_ok = match self.hp.get("use_qk_norm") {
            Some(Value::Bool(q)) => *q == (e != 128),
            _ => true,
        };
        self.need(qk_ok, "llama.cpp uses the q / k norm unless the model has 128 experts")?;
        self.need(self.hp.get("moe_layers").is_none() || self.hp.get("moe_layers") == Some(&Value::Null),
            "llama.cpp places the MoE layers by interleave_moe_layer_step")?;
        if let Some(nr) = as_list(self.hp.get("no_rope_layers")) {
            for l in 0..n {
                if l < nr.len() {
                    let want = if (l + 1) % 4 != 0 { 1 } else { 0 };
                    self.need(nr[l].as_i64() == Some(want), "llama.cpp's NoPE layers are every 4th")?;
                }
            }
        }
        if let Some(ts) = self.layer_types().cloned() {
            for l in 0..n {
                if l < ts.len() {
                    let want = if l % 4 < 3 { "chunked_attention" } else { "full_attention" };
                    let got = match &ts[l] {
                        Value::Str(s) => s.clone(),
                        v => json::write(v),
                    };
                    self.need(got == want, "llama.cpp chunks three layers of four (load_swa_pattern 4)")?;
                }
            }
        }
        let saved = self.hp.clone();
        let inter = self.hp.get("intermediate_size").cloned().unwrap_or(Value::Null);
        self.hp.insert("intermediate_size_moe".into(), inter);
        let mlp_sz = self.hp.get("intermediate_size_mlp").cloned().unwrap_or(Value::Null);
        self.hp.insert("intermediate_size".into(), mlp_sz);
        self.text_params(true)?;
        let vocab = self.hp_num("vocab_size", 0.0) as u32;
        self.wu32("vocab_size", vocab);
        let hd = self.head_dim() as u32;
        self.wu32("rope.dimension_count", hd);
        let step = self.hp_num("interleave_moe_layer_step", 1.0) as u32;
        self.wu32("interleave_moe_layer_step", step);
        let e_ff = self.hp_num("intermediate_size_moe", 0.0) as u32;
        self.wu32("expert_feed_forward_length", e_ff);
        self.hp = saved;
        self.llama3_freqs()?;
        let m = self.hp_num("intermediate_size", 0.0) as usize;
        let d_dim = self.hp_num("hidden_size", 0.0) as usize;
        let names = self.sorted_names();
        for name0 in names {
            if name0.contains("vision_") || name0.contains("multi_modal_projector") || name0.contains("patch_embedding") {
                continue;
            }
            let name = name0.strip_prefix("language_model.").unwrap_or(&name0).to_string();
            let v = self.data.get(&name0).cloned().ok_or_else(|| format!("no data for {name0}"))?;
            let sh = self.shapes.get(&name0).cloned().ok_or_else(|| format!("no shape for {name0}"))?;
            if name == "model.embed_tokens.weight" {
                self.put("token_embd.weight", v, sh)?;
            } else if name == "model.norm.weight" {
                self.put("output_norm.weight", v, sh)?;
            } else if name == "lm_head.weight" {
                if !self.bool("tie_word_embeddings") {
                    self.put("output.weight", v, sh)?;
                }
            } else if let Some((l, s0)) = parse_layer(&name) {
                let b = format!("blk.{l}.");
                match s0 {
                    "feed_forward.router.weight" => self.put(&format!("{b}ffn_gate_inp.weight"), v, sh)?,
                    "feed_forward.experts.gate_up_proj" => {
                        let t = transpose_each(&v, e, d_dim, 2 * m);
                        self.put(&format!("{b}ffn_gate_exps.weight"), pick_rows(&t, e, 2 * m, d_dim, 0, 1, m), vec![e as i64, m as i64, d_dim as i64])?;
                        self.put(&format!("{b}ffn_up_exps.weight"), pick_rows(&t, e, 2 * m, d_dim, m, 1, m), vec![e as i64, m as i64, d_dim as i64])?;
                    }
                    "feed_forward.experts.down_proj" => {
                        let t = transpose_each(&v, e, m, d_dim);
                        self.put(&format!("{b}ffn_down_exps.weight"), t, vec![e as i64, d_dim as i64, m as i64])?;
                    }
                    "feed_forward.shared_expert.gate_proj.weight" => self.put(&format!("{b}ffn_gate_shexp.weight"), v, sh)?,
                    "feed_forward.shared_expert.up_proj.weight" => self.put(&format!("{b}ffn_up_shexp.weight"), v, sh)?,
                    "feed_forward.shared_expert.down_proj.weight" => self.put(&format!("{b}ffn_down_shexp.weight"), v, sh)?,
                    _ => {
                        let s = s0.replace("feed_forward.", "mlp.");
                        let g = Self::attn_or_mlp(&s)?;
                        self.put(&format!("{b}{g}"), v, sh)?;
                    }
                }
            } else {
                return Err(format!("unmapped tensor {name}"));
            }
        }
        self.vocab()
    }

    // ------------------------------------------------------------------ attention / state-space hybrids

    fn mamba2_tensor(&mut self, b: &str, s: &str, v: Vec<f32>, sh: Vec<i64>, groups: usize) -> R<bool> {
        match s {
            "in_proj.weight" => self.put(&format!("{b}ssm_in.weight"), v, sh)?,
            "conv1d.weight" => {
                let shape = vec![sh[0], sh[2]];
                self.put(&format!("{b}ssm_conv1d.weight"), v, shape)?
            }
            "conv1d.bias" => self.put(&format!("{b}ssm_conv1d.bias"), v, sh)?,
            "dt_bias" => self.put(&format!("{b}ssm_dt.bias"), v, sh)?,
            "A_log" => {
                let a = neg_exp(&v);
                let shape = vec![sh[0], 1];
                self.put(&format!("{b}ssm_a"), a, shape)?
            }
            "D" => {
                let shape = vec![sh[0], 1];
                self.put(&format!("{b}ssm_d"), v, shape)?
            }
            "norm.weight" => {
                let shape = vec![groups as i64, sh[0] / groups as i64];
                self.put(&format!("{b}ssm_norm.weight"), v, shape)?
            }
            "out_proj.weight" => self.put(&format!("{b}ssm_out.weight"), v, sh)?,
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn permuted_attention(&mut self, b: &str, s: &str, v: &[f32], sh: &[i64], prefix: &str) -> R<()> {
        let heads = self.hp_num("num_attention_heads", 0.0) as usize;
        let kv = if self.has("num_key_value_heads") { self.hp_num("num_key_value_heads", heads as f64) as usize } else { heads };
        let n = &s[prefix.len()..];
        let d = match n {
            "q_proj.weight" => permute(v, sh[0] as usize, sh[1] as usize, heads),
            "k_proj.weight" => permute(v, sh[0] as usize, sh[1] as usize, kv),
            _ => v.to_vec(),
        };
        let g = Self::attn_or_mlp(&format!("self_attn.{n}"))?;
        self.put(&format!("{b}{g}"), d, sh.to_vec())
    }

    fn granite_hybrid(&mut self) -> R<()> {
        self.begin("granitehybrid");
        let n = self.layers();
        let dim = self.hp_num("hidden_size", 0.0) as usize;
        let heads = self.hp_num("num_attention_heads", 0.0) as usize;
        let types = self.layer_types().cloned().ok_or("layer_types")?;
        let mut attn = vec![false; n];
        let mut any_ssm = false;
        for l in 0..n {
            if l < types.len() {
                let is_attn = match &types[l] {
                    Value::Str(s) => s == "attention",
                    v => json::write(v) == "attention",
                };
                attn[l] = is_attn;
                any_ssm |= !is_attn;
            }
        }
        let pe = matches!(self.hp.get("position_embedding_type"), Some(Value::Str(s)) if s == "rope");
        self.need(!any_ssm || !pe, "llama.cpp's granitehybrid has no RoPE next to Mamba layers")?;
        self.need(
            !self.has("head_dim") || self.hp_num("head_dim", 0.0) as usize == dim / heads,
            "GraniteModel drops head_dim: it must be hidden_size / heads",
        )?;
        let groups = self.hp_num("mamba_n_groups", 1.0) as usize;
        self.need(groups == 1, "llama.cpp normalizes the Mamba-2 output per group, transformers' Granite over all of d_inner")?;
        let inner = (self.hp_num("mamba_expand", 2.0) * dim as f64) as usize;
        let mh = self.hp_num("mamba_n_heads", 0.0) as usize;
        let md = self.hp_num("mamba_d_head", 0.0) as usize;
        self.need(inner == 2 * dim && inner == mh * md,
            "llama.cpp supports an expansion factor of 2 (mamba_n_heads x mamba_d_head = 2 x hidden_size)")?;
        let saved = self.hp.clone();
        self.hp.shift_remove("head_dim");
        self.text_params(true)?;
        self.hp = saved;
        let vocab = self.hp_num("vocab_size", 0.0) as u32;
        self.wu32("vocab_size", vocab);
        self.wu32("rope.dimension_count", (dim / heads) as u32);
        for (from, to) in [
            ("attention_multiplier", "attention.scale"),
            ("embedding_multiplier", "embedding_scale"),
            ("residual_multiplier", "residual_scale"),
            ("logits_scaling", "logit_scale"),
        ] {
            let val = self.hp_num(from, 0.0);
            if val != 0.0 {
                self.wf32(to, val as f32);
            }
        }
        if self.hp_num("shared_intermediate_size", 0.0) != 0.0 {
            let v = self.hp_num("shared_intermediate_size", 0.0) as u32;
            self.wu32("expert_shared_feed_forward_length", v);
        }
        let dc = self.hp_num("mamba_d_conv", 4.0) as u32;
        self.wu32("ssm.conv_kernel", dc);
        let ds = self.hp_num("mamba_d_state", 256.0) as u32;
        self.wu32("ssm.state_size", ds);
        self.wu32("ssm.group_count", groups as u32);
        self.wu32("ssm.inner_size", inner as u32);
        self.wu32("ssm.time_step_rank", mh as u32);
        let kv_heads = self.hp_num("num_key_value_heads", heads as f64) as i32;
        let kv: Vec<i32> = (0..n).map(|l| if attn[l] { kv_heads } else { 0 }).collect();
        self.wi32s("attention.head_count_kv", &kv);
        self.wbool("rope.scaling.finetuned", !any_ssm);
        if any_ssm {
            self.wu32("context_length", 1 << 20);
        }
        let experts = self.hp_num("num_local_experts", 0.0) > 0.0;
        let e = self.hp_num("num_local_experts", 0.0) as usize;
        let m = self.hp_num("intermediate_size", 0.0) as usize;
        let sm = self.hp_num("shared_intermediate_size", m as f64) as usize;
        let names = self.sorted_names();
        for name in names {
            let v = self.data.get(&name).cloned().ok_or_else(|| format!("no data for {name}"))?;
            let sh = self.shapes.get(&name).cloned().ok_or_else(|| format!("no shape for {name}"))?;
            if name == "model.embed_tokens.weight" {
                self.put_hf("token_embd.weight", &name)?;
            } else if name == "model.norm.weight" {
                self.put_hf("output_norm.weight", &name)?;
            } else if name == "lm_head.weight" {
                if !self.bool("tie_word_embeddings") {
                    self.put_hf("output.weight", &name)?;
                }
            } else if let Some((l, s0)) = parse_layer(&name) {
                let b = format!("blk.{l}.");
                if let Some(sub) = s0.strip_prefix("mamba.") {
                    let ok = self.mamba2_tensor(&b, sub, v.clone(), sh.clone(), groups)?;
                    self.need(ok, &format!("unmapped tensor {name}"))?;
                } else if s0.starts_with("self_attn.") {
                    self.permuted_attention(&b, s0, &v, &sh, "self_attn.")?;
                } else {
                    match s0 {
                        "input_layernorm.weight" => self.put(&format!("{b}attn_norm.weight"), v, sh)?,
                        "post_attention_layernorm.weight" => self.put(&format!("{b}ffn_norm.weight"), v, sh)?,
                        "block_sparse_moe.router.layer.weight" => self.put(&format!("{b}ffn_gate_inp.weight"), v, sh)?,
                        "block_sparse_moe.input_linear.weight" => {
                            self.put(&format!("{b}ffn_gate_exps.weight"), pick_rows(&v, e, 2 * m, dim, 0, 1, m), vec![e as i64, m as i64, dim as i64])?;
                            self.put(&format!("{b}ffn_up_exps.weight"), pick_rows(&v, e, 2 * m, dim, m, 1, m), vec![e as i64, m as i64, dim as i64])?;
                        }
                        "block_sparse_moe.output_linear.weight" => self.put(&format!("{b}ffn_down_exps.weight"), v, sh)?,
                        "shared_mlp.input_linear.weight" => {
                            let (g, u) = halves(&v, sm, dim);
                            self.put(&format!("{b}{}", if experts { "ffn_gate_shexp.weight" } else { "ffn_gate.weight" }), g, vec![sm as i64, dim as i64])?;
                            self.put(&format!("{b}{}", if experts { "ffn_up_shexp.weight" } else { "ffn_up.weight" }), u, vec![sm as i64, dim as i64])?;
                        }
                        "shared_mlp.output_linear.weight" => {
                            self.put(&format!("{b}{}", if experts { "ffn_down_shexp.weight" } else { "ffn_down.weight" }), v, sh)?
                        }
                        _ => return Err(format!("unmapped tensor {name}")),
                    }
                }
            } else {
                return Err(format!("unmapped tensor {name}"));
            }
        }
        self.vocab()
    }

    fn nemotron_h(&mut self) -> R<()> {
        self.begin("nemotron_h");
        let pattern = match self.hp.get("hybrid_override_pattern") {
            Some(Value::Str(s)) => s.clone(),
            Some(v) => json::write(v),
            None => "null".to_string(),
        };
        let n = pattern.len();
        self.need(n == self.layers(), "hybrid_override_pattern has one character per layer")?;
        self.need(
            !pattern.contains('E') && !non_null(self.hp.get("num_experts_per_tok")),
            "Nemotron-H MoE is the nemotron_h_moe architecture",
        )?;
        self.need(self.hp_num("time_step_min", 0.001) == 0.0, "llama.cpp does not clamp the step size at time_step_min")?;
        let dim = self.hp_num("hidden_size", 0.0) as usize;
        let heads = self.hp_num("num_attention_heads", 0.0) as usize;
        let head_dim = if self.has("head_dim") {
            self.hp_num("head_dim", 0.0) as u32
        } else {
            (dim / heads.max(1)) as u32
        };
        let groups = self.hp_num("n_groups", 8.0) as usize;
        let mh = self.hp_num("mamba_num_heads", 0.0) as usize;
        let inner = mh * self.hp_num("mamba_head_dim", 0.0) as usize;
        self.wu32("block_count", n as u32);
        self.wu32("context_length", 1 << 20);
        self.wu32("embedding_length", dim as u32);
        let ff = self.hp_num("intermediate_size", 0.0) as i32;
        let mut ffs = vec![0i32; n];
        let mut kv = vec![0i32; n];
        let kv_heads = self.hp_num("num_key_value_heads", heads as f64) as i32;
        for l in 0..n {
            let ch = pattern.as_bytes()[l] as char;
            ffs[l] = if ch == '-' { ff } else { 0 };
            kv[l] = if ch == '*' { kv_heads } else { 0 };
        }
        self.wi32s("feed_forward_length", &ffs);
        self.wu32("attention.head_count", heads as u32);
        self.wi32s("attention.head_count_kv", &kv);
        let eps = self.hp_num("layer_norm_epsilon", 1e-5) as f32;
        self.wf32("attention.layer_norm_epsilon", eps);
        let vocab = self.hp_num("vocab_size", 0.0) as u32;
        self.wu32("vocab_size", vocab);
        self.wu32("rope.dimension_count", (dim / heads) as u32);
        let ck = self.hp_num("conv_kernel", 4.0) as u32;
        self.wu32("ssm.conv_kernel", ck);
        let ss = self.hp_num("ssm_state_size", 128.0) as u32;
        self.wu32("ssm.state_size", ss);
        self.wu32("ssm.group_count", groups as u32);
        self.wu32("ssm.inner_size", inner as u32);
        self.wu32("ssm.time_step_rank", mh as u32);
        self.wbool("rope.scaling.finetuned", false);
        self.wu32("attention.key_length", head_dim);
        self.wu32("attention.value_length", head_dim);
        self.w.u32("general.file_type", 1);
        let names = self.sorted_names();
        for name in names {
            let v = self.data.get(&name).cloned().ok_or_else(|| format!("no data for {name}"))?;
            let sh = self.shapes.get(&name).cloned().ok_or_else(|| format!("no shape for {name}"))?;
            if name == "backbone.embeddings.weight" {
                self.put_hf("token_embd.weight", &name)?;
            } else if name == "backbone.norm_f.weight" {
                self.put_hf("output_norm.weight", &name)?;
            } else if name == "lm_head.weight" {
                if !self.bool("tie_word_embeddings") {
                    self.put_hf("output.weight", &name)?;
                }
            } else if let Some((l, s0)) = parse_backbone_layer(&name) {
                let b = format!("blk.{l}.");
                let kind = pattern.as_bytes()[l] as char;
                if s0 == "norm.weight" {
                    self.put(&format!("{b}attn_norm.weight"), v, sh)?;
                } else if kind == 'M' {
                    let sub = s0.strip_prefix("mixer.").unwrap_or(s0);
                    let ok = self.mamba2_tensor(&b, sub, v.clone(), sh.clone(), groups)?;
                    self.need(ok, &format!("unmapped tensor {name}"))?;
                } else if kind == '*' {
                    self.permuted_attention(&b, s0, &v, &sh, "mixer.")?;
                } else {
                    match s0 {
                        "mixer.up_proj.weight" => self.put(&format!("{b}ffn_up.weight"), v, sh)?,
                        "mixer.down_proj.weight" => self.put(&format!("{b}ffn_down.weight"), v, sh)?,
                        _ => return Err(format!("unmapped tensor {name}")),
                    }
                }
            } else {
                return Err(format!("unmapped tensor {name}"));
            }
        }
        self.vocab()
    }

    fn jamba(&mut self) -> R<()> {
        self.begin("jamba");
        let n = self.layers();
        let dim = self.hp_num("hidden_size", 0.0) as usize;
        let inner = (self.hp_num("mamba_expand", 2.0) * dim as f64) as usize;
        self.need(inner == 2 * dim, "llama.cpp supports an expansion factor of 2")?;
        let offset = self.hp_num("attn_layer_offset", 4.0) as usize;
        let period = self.hp_num("attn_layer_period", 8.0) as usize;
        let mut kv = vec![0i32; n];
        let kv_heads = self.hp_num("num_key_value_heads", 0.0) as i32;
        for l in offset..n {
            if period > 0 && (l - offset) % period == 0 {
                kv[l] = kv_heads;
            }
        }
        self.wu32("block_count", n as u32);
        let ctx = self.hp_num("max_position_embeddings", 0.0) as u32;
        self.wu32("context_length", ctx);
        self.wu32("embedding_length", dim as u32);
        let ff = self.hp_num("intermediate_size", 0.0) as u32;
        self.wu32("feed_forward_length", ff);
        let heads = self.hp_num("num_attention_heads", 0.0) as u32;
        self.wu32("attention.head_count", heads);
        self.wi32s("attention.head_count_kv", &kv);
        let ck = self.hp_num("mamba_d_conv", 4.0) as u32;
        self.wu32("ssm.conv_kernel", ck);
        self.wu32("ssm.inner_size", inner as u32);
        let ss = self.hp_num("mamba_d_state", 16.0) as u32;
        self.wu32("ssm.state_size", ss);
        let dt = if self.has("mamba_dt_rank") {
            self.hp_num("mamba_dt_rank", 0.0) as u32
        } else {
            dim.div_ceil(16) as u32
        };
        self.wu32("ssm.time_step_rank", dt);
        let eps = if self.has("layer_norm_epsilon") {
            self.hp_num("layer_norm_epsilon", 1e-6)
        } else {
            self.hp_num("rms_norm_eps", 1e-6)
        } as f32;
        self.wf32("attention.layer_norm_rms_epsilon", eps);
        let e = self.expert_count();
        self.wu32("expert_count", e as u32);
        let used = self.hp_num("num_experts_per_tok", 0.0) as u32;
        self.wu32("expert_used_count", used);
        self.w.u32("general.file_type", 1);
        let names = self.sorted_names();
        for name in names {
            let v = self.data.get(&name).cloned().ok_or_else(|| format!("no data for {name}"))?;
            let sh = self.shapes.get(&name).cloned().ok_or_else(|| format!("no shape for {name}"))?;
            if name == "model.embed_tokens.weight" {
                self.put_hf("token_embd.weight", &name)?;
            } else if name == "model.final_layernorm.weight" {
                self.put_hf("output_norm.weight", &name)?;
            } else if name == "lm_head.weight" {
                if !self.bool("tie_word_embeddings") {
                    self.put_hf("output.weight", &name)?;
                }
            } else if let Some((l, s0)) = parse_layer(&name) {
                let b = format!("blk.{l}.");
                if s0.contains(".experts.") {
                    continue;
                }
                if s0 == "mamba.conv1d.weight" {
                    let shape = vec![sh[0], sh[2]];
                    self.put(&format!("{b}ssm_conv1d.weight"), v, shape)?;
                } else if s0 == "mamba.A_log" {
                    let a = neg_exp(&v);
                    self.put(&format!("{b}ssm_a"), a, sh)?;
                } else {
                    let g = match s0 {
                        "input_layernorm.weight" => "attn_norm.weight".to_string(),
                        "pre_ff_layernorm.weight" => "ffn_norm.weight".to_string(),
                        "feed_forward.router.weight" => "ffn_gate_inp.weight".to_string(),
                        "feed_forward.gate_proj.weight" => "ffn_gate.weight".to_string(),
                        "feed_forward.up_proj.weight" => "ffn_up.weight".to_string(),
                        "feed_forward.down_proj.weight" => "ffn_down.weight".to_string(),
                        "mamba.in_proj.weight" => "ssm_in.weight".to_string(),
                        "mamba.conv1d.bias" => "ssm_conv1d.bias".to_string(),
                        "mamba.x_proj.weight" => "ssm_x.weight".to_string(),
                        "mamba.dt_proj.weight" => "ssm_dt.weight".to_string(),
                        "mamba.dt_proj.bias" => "ssm_dt.bias".to_string(),
                        "mamba.D" => "ssm_d".to_string(),
                        "mamba.out_proj.weight" => "ssm_out.weight".to_string(),
                        "mamba.dt_layernorm.weight" => "ssm_dt_norm.weight".to_string(),
                        "mamba.b_layernorm.weight" => "ssm_b_norm.weight".to_string(),
                        "mamba.c_layernorm.weight" => "ssm_c_norm.weight".to_string(),
                        "mamba.conv1d.weight" | "mamba.A_log" => unreachable!(),
                        _ => Self::attn_or_mlp(s0)?,
                    };
                    self.put(&format!("{b}{g}"), v, sh)?;
                }
            } else {
                return Err(format!("unmapped tensor {name}"));
            }
        }
        for l in 0..n {
            let ep = format!("model.layers.{l}.feed_forward.experts.");
            if !self.data.contains_key(&format!("{ep}0.gate_proj.weight")) {
                continue;
            }
            for (part, out_name) in [
                ("down_proj", "ffn_down_exps"),
                ("gate_proj", "ffn_gate_exps"),
                ("up_proj", "ffn_up_exps"),
            ] {
                let first = format!("{ep}0.{part}.weight");
                let sh = self.shapes.get(&first).cloned().ok_or_else(|| format!("no shape for {first}"))?;
                let per = (sh[0] * sh[1]) as usize;
                let mut all = Vec::with_capacity(e * per);
                for x in 0..e {
                    let key = format!("{ep}{x}.{part}.weight");
                    let one = self.data.get(&key).ok_or_else(|| format!("no data for {key}"))?;
                    all.extend_from_slice(one);
                }
                self.put(&format!("blk.{l}.{out_name}.weight"), all, vec![e as i64, sh[0], sh[1]])?;
            }
        }
        self.vocab()
    }

    // ------------------------------------------------------------------ tensors

    fn put_hf(&mut self, gguf_name: &str, hf_name: &str) -> R<()> {
        let d = self.data.get(hf_name).cloned().ok_or_else(|| format!("no data for {hf_name}"))?;
        let sh = self.shapes.get(hf_name).cloned().ok_or_else(|| format!("no shape for {hf_name}"))?;
        self.put(gguf_name, d, sh)
    }

    fn put(&mut self, gguf_name: &str, d: Vec<f32>, shape: Vec<i64>) -> R<()> {
        if self.out.insert(gguf_name.to_string(), T { data: d, shape }).is_some() {
            return Err(format!("duplicate tensor {gguf_name}"));
        }
        Ok(())
    }

    fn fuse_qkv(&mut self) {
        for l in 0..self.layers() {
            for suffix in [".weight", ".bias"] {
                let qk = format!("blk.{l}.attn_q{suffix}");
                let kk = format!("blk.{l}.attn_k{suffix}");
                let vk = format!("blk.{l}.attn_v{suffix}");
                let (q, k, v) = match (self.out.get(&qk).cloned(), self.out.get(&kk).cloned(), self.out.get(&vk).cloned()) {
                    (Some(q), Some(k), Some(v)) => (q, k, v),
                    _ => continue,
                };
                let mut f = Vec::with_capacity(q.data.len() + k.data.len() + v.data.len());
                f.extend_from_slice(&q.data);
                f.extend_from_slice(&k.data);
                f.extend_from_slice(&v.data);
                let mut shape = q.shape.clone();
                shape[0] = q.shape[0] + k.shape[0] + v.shape[0];
                self.out.remove(&qk);
                self.out.remove(&kk);
                self.out.remove(&vk);
                self.out.insert(format!("blk.{l}.attn_qkv{suffix}"), T { data: f, shape });
            }
        }
    }

    fn emit(&mut self) -> R<()> {
        if self.opt.fuse_qkv {
            self.fuse_qkv();
        }
        let out = std::mem::take(&mut self.out);
        for (name, t) in out {
            let dims: Vec<i64> = t.shape.iter().rev().copied().collect();
            let f32_only = t.shape.len() <= 1
                || name.ends_with("_norm.weight")
                || name.ends_with("ffn_gate_inp.weight")
                || name.ends_with("ssm_conv1d.weight")
                || !name.ends_with(".weight");
            let cols = *t.shape.last().unwrap_or(&0);
            if f32_only || self.opt.outtype == Outtype::F32 {
                self.w.f32_tensor(&name, &dims, &t.data);
            } else if cols % 32 != 0 {
                if self.opt.outtype == Outtype::Q8_0 {
                    self.w.tensor(&name, GgmlType::F16, &dims, f16_bytes(&t.data));
                } else {
                    self.w.f32_tensor(&name, &dims, &f16_round(&t.data));
                }
            } else {
                let blocks = q8_blocks(&t.data);
                if self.opt.outtype == Outtype::Q8_0 {
                    self.w.tensor(&name, GgmlType::Q8_0, &dims, blocks);
                } else {
                    self.w.f32_tensor(&name, &dims, &dequant_q8(&blocks));
                }
            }
        }
        let raw = std::mem::take(&mut self.raw_tensors);
        for (name, (ty, dims, bytes)) in raw {
            if self.opt.dequant_raw && self.opt.outtype == Outtype::DeqQ8_0 && ty == GgmlType::MXFP4 {
                let kv: [f32; 16] = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0];
                let mut out = vec![0f32; bytes.len() / 17 * 32];
                for b in 0..bytes.len() / 17 {
                    let d = 2f64.powf((bytes[b * 17] as i32 - 128) as f64) as f32;
                    for j in 0..16 {
                        let v = bytes[b * 17 + 1 + j];
                        out[b * 32 + j] = kv[(v & 15) as usize] * d;
                        out[b * 32 + j + 16] = kv[(v >> 4) as usize] * d;
                    }
                }
                let rounded = dequant_q8(&q8_blocks(&out));
                self.w.f32_tensor(&name, &dims, &rounded);
                continue;
            }
            self.w.tensor(&name, ty, &dims, bytes);
        }
        Ok(())
    }

    // ------------------------------------------------------------------ vocabulary

    fn vocab(&mut self) -> R<()> {
        const MERGES: [&[&str]; 15] = [
            &["Ġ", "t"],
            &["h", "e"],
            &["Ġt", "he"],
            &["i", "n"],
            &["Ġ", "a"],
            &["e", "r"],
            &["o", "n"],
            &["Ġ", "s"],
            &["a", "n"],
            &["Ġ", "o"],
            &["r", "e"],
            &["Ġt", "o"],
            &["e", "s"],
            &["Ġ", "w"],
            &["i", "t"],
        ];
        let embd = self.out.get("token_embd.weight").map_or(0, |t| if t.shape[0] > 0 { t.shape[0] as usize } else { 0 });
        let mut tokens = vec![String::new(); embd];
        let mut types = vec![0i32; embd];
        let bc = byte_chars();
        for i in 0..embd {
            if i < 256 {
                tokens[i] = bc[i].clone();
                types[i] = 1;
            } else {
                tokens[i] = format!("<unused_{i}>");
                types[i] = 5;
            }
        }
        let mut merges = Vec::new();
        let mut id = 256usize;
        for m in MERGES {
            if id < embd {
                tokens[id] = format!("{}{}", m[0], m[1]);
                types[id] = 1;
            }
            merges.push(format!("{} {}", m[0], m[1]));
            id += 1;
        }
        let mut specials = Vec::new();
        for key in ["bos_token_id", "eos_token_id", "pad_token_id"] {
            let v = if self.has_raw(key) { self.raw.get(key) } else { self.hp.get(key) };
            match v {
                Some(Value::Long(n)) => specials.push(*n as i32),
                Some(Value::Double(d)) => specials.push(*d as i32),
                Some(Value::Array(l)) => {
                    for o in l {
                        if let Some(n) = o.as_i64() {
                            specials.push(n as i32);
                        }
                    }
                }
                _ => {}
            }
        }
        for s in specials {
            if s >= 0 && (s as usize) < embd {
                tokens[s as usize] = format!("<|special_{s}|>");
                types[s as usize] = 3;
            }
        }
        self.w
            .str("tokenizer.ggml.model", "gpt2")
            .str("tokenizer.ggml.pre", "default")
            .strings("tokenizer.ggml.tokens", &tokens)
            .i32s("tokenizer.ggml.token_type", &types)
            .strings("tokenizer.ggml.merges", &merges);
        let bos = if self.has_raw("bos_token_id") { self.raw.get("bos_token_id") } else { self.hp.get("bos_token_id") };
        let eos = if self.has_raw("eos_token_id") { self.raw.get("eos_token_id") } else { self.hp.get("eos_token_id") };
        if let Some(v) = bos.and_then(Value::as_i64) {
            self.w.u32("tokenizer.ggml.bos_token_id", v as u32);
        }
        if let Some(v) = eos.and_then(Value::as_i64) {
            self.w.u32("tokenizer.ggml.eos_token_id", v as u32);
        } else if let Some(Value::Array(l)) = eos {
            if let Some(n) = l.first().and_then(Value::as_i64) {
                self.w.u32("tokenizer.ggml.eos_token_id", n as u32);
            }
        }
        if !self.w.has("tokenizer.ggml.add_bos_token") {
            self.w.bool("tokenizer.ggml.add_bos_token", false);
        }
        self.w.bool("tokenizer.ggml.add_eos_token", false);
        Ok(())
    }
}

// ------------------------------------------------------------------ helpers

fn parse_layer(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("model.layers.")?;
    let (num, tail) = rest.split_once('.')?;
    if num.is_empty() || !num.bytes().all(|b| b.is_ascii_digit()) || tail.is_empty() {
        return None;
    }
    Some((num.parse().ok()?, tail))
}

fn parse_backbone_layer(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("backbone.layers.")?;
    let (num, tail) = rest.split_once('.')?;
    if num.is_empty() || !num.bytes().all(|b| b.is_ascii_digit()) || tail.is_empty() {
        return None;
    }
    Some((num.parse().ok()?, tail))
}

fn permute(w: &[f32], rows: usize, cols: usize, n_head: usize) -> Vec<f32> {
    if n_head == 0 || rows % n_head != 0 {
        return w.to_vec();
    }
    let hd = rows / n_head;
    let half = hd / 2;
    let mut out = vec![0f32; w.len()];
    for h in 0..n_head {
        for j in 0..half {
            for c in 0..2 {
                let src = (h * hd + c * half + j) * cols;
                let dst = (h * hd + 2 * j + c) * cols;
                if src + cols <= w.len() && dst + cols <= out.len() {
                    out[dst..dst + cols].copy_from_slice(&w[src..src + cols]);
                }
            }
        }
    }
    out
}

/// gguf-py `quants.Q8_0.quantize_blocks`: d = amax / 127 (f32), q = round-half-away(x / d), d stored as f16.
pub fn q8_blocks(x: &[f32]) -> Vec<u8> {
    let nb = x.len() / 32;
    let mut b = Vec::with_capacity(nb * 34);
    for i in 0..nb {
        let mut amax = 0f32;
        for j in 0..32 {
            amax = amax.max(x[i * 32 + j].abs());
        }
        let d = amax / 127f32;
        let id = if d == 0.0 { 0.0 } else { 1f32 / d };
        b.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for j in 0..32 {
            let v = x[i * 32 + j] * id;
            let a = v.abs();
            let fl = (a as f64).floor() as f32;
            let r = fl + ((2f32 * (a - fl)) as f64).floor() as f32;
            let q = if v < 0.0 { -r } else { r };
            let q = q as i32;
            let q = q.clamp(-128, 127) as i8 as u8;
            b.push(q);
        }
    }
    b
}

pub fn dequant_q8(blocks: &[u8]) -> Vec<f32> {
    let mut out = vec![0f32; blocks.len() / 34 * 32];
    for i in 0..blocks.len() / 34 {
        let d = f16_to_f32(u16::from_le_bytes([blocks[i * 34], blocks[i * 34 + 1]]));
        for j in 0..32 {
            out[i * 32 + j] = (blocks[i * 34 + 2 + j] as i8) as f32 * d;
        }
    }
    out
}

fn f16_bytes(x: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(x.len() * 2);
    for v in x {
        b.extend_from_slice(&f32_to_f16(*v).to_le_bytes());
    }
    b
}

fn f16_round(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| f16_to_f32(f32_to_f16(v))).collect()
}

/// GPT-2's `bytes_to_unicode`.
pub fn byte_chars() -> Vec<String> {
    let mut c = Vec::with_capacity(256);
    let mut bs: Vec<u32> = Vec::new();
    for i in b'!'..=b'~' {
        bs.push(i as u32);
    }
    for i in 0xA1..=0xAC {
        bs.push(i);
    }
    for i in 0xAE..=0xFF {
        bs.push(i);
    }
    let mut n = 0u32;
    for b in 0..256u32 {
        let code = if bs.contains(&b) { b } else { let c = 256 + n; n += 1; c };
        c.push(char::from_u32(code).expect("valid scalar").to_string());
    }
    c
}

fn nib(b: &[u8], off: usize, k: usize) -> u8 {
    let v = b[off + (k >> 1)] as u32;
    if k & 1 == 0 { (v & 0xF) as u8 } else { (v >> 4) as u8 }
}

fn transpose_each(d: &[f32], e: usize, a: usize, b: usize) -> Vec<f32> {
    let mut t = vec![0f32; d.len()];
    for x in 0..e {
        for i in 0..a {
            for j in 0..b {
                t[(x * b + j) * a + i] = d[(x * a + i) * b + j];
            }
        }
    }
    t
}

fn pick_rows(d: &[f32], e: usize, rows: usize, cols: usize, start: usize, step: usize, n: usize) -> Vec<f32> {
    let mut o = vec![0f32; e * n * cols];
    for x in 0..e {
        for r in 0..n {
            let src = (x * rows + start + r * step) * cols;
            let dst = (x * n + r) * cols;
            o[dst..dst + cols].copy_from_slice(&d[src..src + cols]);
        }
    }
    o
}

fn neg_exp(d: &[f32]) -> Vec<f32> {
    d.iter().map(|&x| -(x as f64).exp() as f32).collect()
}

fn halves(v: &[f32], rows_each: usize, cols: usize) -> (Vec<f32>, Vec<f32>) {
    let n = rows_each * cols;
    (v[..n].to_vec(), v[n..2 * n].to_vec())
}

/// CLI of `HfToGguf`: `HfToGguf <hf-dir> <out.gguf> f32|q8_0|deq-q8_0 [--legacy-mla] [--fuse-qkv] [--fuse-gate-up-exps]`.
pub fn main(args: &[String]) -> Result<(), (i32, String)> {
    if args.len() < 3 {
        return Err((
            2,
            "usage: HfToGguf <hf-dir> <out.gguf> f32|q8_0|deq-q8_0 [--legacy-mla] [--fuse-qkv] [--fuse-gate-up-exps]"
                .to_string(),
        ));
    }
    let t = Outtype::parse(&args[2]).map_err(|s| (1, s))?;
    let flags = &args[3..];
    let opt = Options {
        outtype: t,
        legacy_mla: flags.iter().any(|f| f == "--legacy-mla"),
        fuse_qkv: flags.iter().any(|f| f == "--fuse-qkv"),
        fuse_gate_up_exps: flags.iter().any(|f| f == "--fuse-gate-up-exps"),
        arch_override: None,
        dequant_raw: false,
    };
    let a = convert(Path::new(&args[0]), Path::new(&args[1]), opt).map_err(|e| (1, e))?;
    println!("{}: {a}", args[1]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_blocks_match_the_gguf_layout() {
        let mut x = vec![0f32; 32];
        x[0] = 1.0;
        x[1] = -1.0;
        x[2] = 0.5;
        let b = q8_blocks(&x);
        assert_eq!(b.len(), 34);
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        assert!((d - 1.0 / 127.0).abs() < 1e-4);
        assert_eq!(b[2] as i8, 127);
        assert_eq!(b[3] as i8, -127);
        assert_eq!(b[4] as i8, 64);
        let back = dequant_q8(&b);
        assert_eq!(back.len(), 32);
        assert!((back[0] - 1.0).abs() < 1e-3);
        assert!((back[1] + 1.0).abs() < 1e-3);
    }

    #[test]
    fn byte_chars_is_gpt2_bytes_to_unicode() {
        let c = byte_chars();
        assert_eq!(c.len(), 256);
        assert_eq!(c[b'!' as usize], "!");
        assert_eq!(c[0], "\u{0100}");
        assert_eq!(c[32], "\u{0120}");
        assert_eq!(c[127], "\u{0121}");
        assert_eq!(c[0xff], "\u{00ff}");
        assert_eq!(c.iter().collect::<std::collections::BTreeSet<_>>().len(), 256);
    }
}
