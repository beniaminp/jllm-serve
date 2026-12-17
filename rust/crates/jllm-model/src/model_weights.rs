//! Port of `model/ModelWeights.java`: the quantized weights of a model: the embedding, one [`LayerWeights`] per layer
//! loaded for exactly what the [`Architecture`]'s layer spec asks, the final norm and the LM head.
//!
//! Linear layers use the requested format (Q4_0 by default); the embedding / LM head always uses Q8_0 (or Q6_K) because
//! small models are sensitive to output-layer precision. Gate and up projections are fused into one matrix; in MoE layers
//! all experts are stacked into one gate/up tensor and one down tensor.
//!
//! Where Java holds an `AutoCloseable owner` (the mapped file or GGUF), the weights here hold a type-erased `Box<dyn Any>`:
//! the tensors are `Arc`-backed [`jllm_formats::Bytes`] that keep their mapping alive by themselves, so the owner is only
//! kept to give a loader a place to hang what else must live as long as the weights (a GGUF's requantized buffers).
//!
//! `ModelWeights.load` converts a missing cache with `ModelConverter` ([`crate::model_converter::ModelConverter`], package
//! M4); that call goes through the [`Converter`] trait.
#![forbid(unsafe_code)]

use crate::arch::Architecture;
use crate::decoder::Decoder;
use crate::hybrid::HybridArch;
use crate::mamba::MambaArch;
use crate::qwen3next::Qwen3NextArch;
use crate::quant_file::{self, CacheError, Identity, QuantFile};
use crate::shard_provider::ShardProvider;
use crate::weights::{DecoderLayer, HybridLayer, LayerWeights, MambaLayer, Qwen3NextLayer, Qwen3NextMtp, STALE_HINT};
use jllm_base::{Error, Result};
use jllm_formats::{QTensor, QType, TensorSource};
use std::any::Any;
use std::path::Path;
use std::time::Instant;

/// Converts a Hugging Face checkpoint in `dir` into the quantized cache (`ModelConverter.convert`).
pub trait Converter {
    /// Writes `jllm-<quant>[-h6k].bin` / `.json` into `dir`. `identity` is `repo@revision` as the model was requested,
    /// recorded in the cache (with the provider's commit); `None` for local files.
    fn convert(&self, dir: &Path, arch: &Architecture, quant: QType, head: QType, shards: &dyn ShardProvider, identity: Option<&str>) -> Result<()>;
}

/// A converter that always refuses (for tests and read-only tools that must never convert), naming the work package.
pub struct NoConverter;

impl Converter for NoConverter {
    fn convert(&self, dir: &Path, _: &Architecture, quant: QType, head: QType, _: &dyn ShardProvider, _: Option<&str>) -> Result<()> {
        Err(Error::Unsupported(format!(
            "no quantized cache {} and the model converter is not part of this build (ModelConverter, Fp8Quant, MlxQuant — WP M4)",
            quant_file::bin_path(dir, quant, head).display()
        )))
    }
}

pub struct ModelWeights {
    pub arch: Architecture,
    pub quant: QType,
    pub embed: QTensor,
    pub lm_head: QTensor,
    pub layers: Vec<LayerWeights>,
    pub final_norm: Vec<f32>,
    /// The multi-token-prediction head of a Qwen3.5 GGUF, `None` if the model has none.
    pub mtp: Option<Qwen3NextMtp>,
    /// The paged / tiered KV pools of this model (`KvPools`): one shared pool per (backend, cache type, block size,
    /// context), created on first use by the loader and released when the weights are unloaded.
    pub kv_pools: jllm_kv::KvPools,
    #[allow(dead_code)] // keeps the loader's buffers alive, see the module docs
    owner: Box<dyn Any + Send + Sync>,
    bytes: u64,
}

impl ModelWeights {
    /// Weights read from any [`TensorSource`] (a quantized cache or a GGUF file): the same loading and shape checks for
    /// both. `owner` lives as long as the weights; `quant` is a label for the dominant weight format (informational);
    /// `bytes` the size of the file(s) behind the weights.
    ///
    /// Errors (`InvalidArgument`) if a tensor is missing or does not match `arch`.
    pub fn of(arch: Architecture, quant: QType, file: &dyn TensorSource, owner: Box<dyn Any + Send + Sync>, bytes: u64) -> Result<ModelWeights> {
        let c = arch.core();
        let mamba = matches!(arch, Architecture::Mamba(_));
        let embed = file.tensor(if mamba { "backbone.embeddings.weight" } else { "model.embed_tokens.weight" })?;
        let lm_head = if file.has("lm_head.weight") { file.tensor("lm_head.weight")? } else { embed.clone() };
        // The engine sizes its logits from vocab_size and backends write lm_head.rows outputs, so both must agree.
        if embed.cols() != c.dim || embed.rows() != c.vocab_size || lm_head.cols() != c.dim || lm_head.rows() != c.vocab_size {
            return Err(Error::invalid(format!(
                "embedding {}x{} / lm_head {}x{} do not match config {arch}{STALE_HINT}",
                embed.rows(),
                embed.cols(),
                lm_head.rows(),
                lm_head.cols()
            )));
        }
        let mut layers = Vec::with_capacity(c.layers);
        let final_norm_name = match &arch {
            Architecture::Mamba(m) => {
                for l in 0..c.layers {
                    layers.push(LayerWeights::Mamba(MambaLayer::load(file, &format!("backbone.layers.{l}."), m)?));
                }
                "backbone.norm_f.weight"
            }
            Architecture::Qwen3Next(q) => {
                for l in 0..c.layers {
                    layers.push(LayerWeights::Qwen3Next(Qwen3NextLayer::load(file, &format!("model.layers.{l}."), q, l)?));
                }
                "model.norm.weight"
            }
            Architecture::Hybrid(h) => {
                for l in 0..c.layers {
                    layers.push(LayerWeights::Hybrid(HybridLayer::load(file, &format!("model.layers.{l}."), h, l)?));
                }
                "model.norm.weight"
            }
            Architecture::Decoder(d) => {
                for l in 0..c.layers {
                    let spec = &d.layers[l];
                    let layer = DecoderLayer::load(file, &format!("model.layers.{l}."), spec)?;
                    if !layer.matches(spec, c.dim) {
                        return Err(Error::invalid(format!("layer {l} weight shapes do not match config {arch}{STALE_HINT}")));
                    }
                    layers.push(LayerWeights::Decoder(layer));
                }
                "model.norm.weight"
            }
        };
        let final_norm = file.floats(final_norm_name)?;
        if final_norm.len() != c.dim {
            return Err(Error::invalid(format!("{final_norm_name} has {} entries, expected {}{STALE_HINT}", final_norm.len(), c.dim)));
        }
        let mtp = match &arch {
            Architecture::Qwen3Next(q) if file.has(&format!("model.layers.{}.nextn.eh_proj", c.layers)) => {
                Some(Qwen3NextMtp::load(file, &format!("model.layers.{}.", c.layers), q, &embed, &lm_head, &final_norm)?)
            }
            _ => None,
        };
        Ok(ModelWeights { arch, quant, embed, lm_head, layers, final_norm, mtp, kv_pools: jllm_kv::KvPools::new(), owner, bytes })
    }

    /// Opens the quantized cache in `dir` (default head: Q8_0), converting the Hugging Face checkpoint first if there is
    /// none. Local checkpoint: no repo / revision is recorded or checked. See [`ModelWeights::load_with_head`].
    pub fn load(dir: &Path, arch: &Architecture, quant: QType, shards: &dyn ShardProvider, converter: &dyn Converter) -> Result<ModelWeights> {
        ModelWeights::load_with_head(dir, arch, quant, quant_file::DEFAULT_HEAD, shards, None, converter)
    }

    /// Opens the quantized cache in `dir` with the embedding / LM head stored as `head` (Q8_0 by default, or Q6_K). The head
    /// format is part of the cache name, so a cache converted with another head is neither read nor overwritten.
    ///
    /// A cache that exists but cannot be used (written by another layout version, an unparseable or corrupt index,
    /// converted from another repo or revision than `identity`, or tensors whose shapes do not match `arch`) is deleted and
    /// converted again. The second attempt must succeed: a shape mismatch after a fresh conversion is a real inconsistency
    /// between the checkpoint and its config and is reported as such.
    ///
    /// `identity` is `repo@revision` the model was requested as (recorded in the cache and compared with what an existing
    /// cache records), or `None` to skip the check for local files.
    pub fn load_with_head(dir: &Path, arch: &Architecture, quant: QType, head: QType, shards: &dyn ShardProvider, identity: Option<&str>, converter: &dyn Converter) -> Result<ModelWeights> {
        let id = Identity::parse(identity, None);
        let mut converted = false;
        if !quant_file::exists(dir, quant, head) {
            converter.convert(dir, arch, quant, head, shards, identity)?;
            converted = true;
        }
        loop {
            let t0 = Instant::now();
            let stale: String = match try_open(dir, arch, quant, head, id.as_ref(), t0) {
                Ok(w) => return Ok(w),
                Err(Attempt::Stale(m)) => m,
                Err(Attempt::Fail(e)) => return Err(e),
            };
            let bin = quant_file::bin_path(dir, quant, head);
            if converted {
                return Err(Error::Io(std::io::Error::other(format!("the freshly converted cache {} does not match the config: {stale}", bin.display()))));
            }
            eprintln!("Reconverting {}: {stale}", bin.file_name().map(|n| n.to_string_lossy()).unwrap_or_default());
            quant_file::delete(dir, quant, head)?;
            converter.convert(dir, arch, quant, head, shards, identity)?;
            converted = true;
        }
    }

    pub fn byte_size(&self) -> u64 {
        self.bytes
    }

    /// The architecture as a decoder; errors for any other (a transformer backend was given the wrong model).
    pub fn decoder(&self) -> Result<&Decoder> {
        match &self.arch {
            Architecture::Decoder(d) => Ok(d),
            a => Err(Error::invalid(format!("not a decoder model: {a}"))),
        }
    }

    /// The architecture as Mamba; errors for any other.
    pub fn mamba_arch(&self) -> Result<&MambaArch> {
        match &self.arch {
            Architecture::Mamba(m) => Ok(m),
            a => Err(Error::invalid(format!("not a Mamba model: {a}"))),
        }
    }

    /// The architecture as an attention / state-space hybrid; errors for any other.
    pub fn hybrid(&self) -> Result<&HybridArch> {
        match &self.arch {
            Architecture::Hybrid(h) => Ok(h),
            a => Err(Error::invalid(format!("not a hybrid model: {a}"))),
        }
    }

    /// The architecture as Qwen3-Next; errors for any other.
    pub fn qwen3_next(&self) -> Result<&Qwen3NextArch> {
        match &self.arch {
            Architecture::Qwen3Next(q) => Ok(q),
            a => Err(Error::invalid(format!("not a Qwen3-Next model: {a}"))),
        }
    }

    /// Layer `l` of a decoder (a decoder's layers are `DecoderLayer`s by construction).
    pub fn decoder_layer(&self, l: usize) -> &DecoderLayer {
        match &self.layers[l] {
            LayerWeights::Decoder(d) => d,
            _ => panic!("layer {l} is not a decoder layer"),
        }
    }

    pub fn hybrid_layer(&self, l: usize) -> &HybridLayer {
        match &self.layers[l] {
            LayerWeights::Hybrid(h) => h,
            _ => panic!("layer {l} is not a hybrid layer"),
        }
    }

    pub fn qwen3_next_layer(&self, l: usize) -> &Qwen3NextLayer {
        match &self.layers[l] {
            LayerWeights::Qwen3Next(q) => q,
            _ => panic!("layer {l} is not a Qwen3-Next layer"),
        }
    }

    pub fn mamba_layer(&self, l: usize) -> &MambaLayer {
        match &self.layers[l] {
            LayerWeights::Mamba(m) => m,
            _ => panic!("layer {l} is not a Mamba layer"),
        }
    }
}

enum Attempt {
    /// The cache cannot be used: delete and reconvert.
    Stale(String),
    Fail(Error),
}

fn try_open(dir: &Path, arch: &Architecture, quant: QType, head: QType, id: Option<&Identity>, t0: Instant) -> std::result::Result<ModelWeights, Attempt> {
    let file = match QuantFile::open(dir, quant, head) {
        Ok(f) => f,
        Err(CacheError::Stale(m)) => return Err(Attempt::Stale(m)),
        Err(CacheError::Other(e)) => return Err(Attempt::Fail(e)),
    };
    if let Some(id) = id
        && !id.same_as(file.identity())
    {
        let from = file.identity().map_or_else(|| "local files".to_string(), Identity::name);
        return Err(Attempt::Stale(format!("it was converted from {from}, not {}", id.name())));
    }
    let size = file.byte_size();
    // a tensor that is missing or has the wrong shape: the cache was written for another checkpoint or config
    let w = match ModelWeights::of(arch.clone(), quant, &file, Box::new(()), size) {
        Ok(w) => w,
        Err(Error::InvalidArgument(m)) => return Err(Attempt::Stale(m)),
        Err(e) => return Err(Attempt::Fail(e)),
    };
    if w.embed.qtype() != head {
        return Err(Attempt::Stale(format!("its embedding is {}, not {head}", w.embed.qtype())));
    }
    eprintln!("Mapped {} weights ({quant}, {:.0} MB) in {:.2}s", arch.core().architecture, size as f64 / 1e6, t0.elapsed().as_secs_f64());
    Ok(w)
}
