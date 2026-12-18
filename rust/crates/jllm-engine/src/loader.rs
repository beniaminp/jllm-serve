//! Port of `ModelLoader.java`: resolves, downloads and loads a model as the settings describe it — a Hugging
//! Face safetensors checkpoint (quantized once into a cache), a GGUF repository or a local `.gguf` file — on the
//! configured backend, with speculative decoding when enabled.
//!
//! Work package L1 of docs/30 §30.9.4; the chapter is `rust/docs/20-loader-and-budget.md`.
//!
//! What is wired here is the complete Java loader path: dense CPU models (`CpuModel`), the hybrids / Mamba /
//! Qwen3-Next CPU backends (`CpuModel` selection), Metal backends for dense grouped-query attention, latent attention
//! (MLA), mixture-of-experts with the CPU-expert split / memory planner, per-layer head shapes, and the
//! Qwen3-Next / hybrid / Mamba families (`MetalBackend`, `Qwen3NextMetalBackend`, `HybridMetalBackend`,
//! `MambaMetalBackend`), the paged / sparse / tiered KV pools (`KvPools`, `CpuModel::new_with_pool`,
//! `MetalBackend::new_kv_pool`), the batch group for batched and mixed passes (`BatchGroup`), speculative decoding
//! (`Speculator`, `DraftModel`), and the multimodal projector (`Mmproj` + the `VisionContext` opener hook over
//! `VisionContext.open`).
#![forbid(unsafe_code)]

use std::collections::{BTreeSet, HashMap};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use jllm_base::{Error, Result, Settings, Value, json};
use jllm_cpu::{CpuModel, CpuOptions};
use jllm_formats::{GgufFile, QType};
use jllm_kv::{KvDtype, KvPool, KvSparse, KvTierConfig, Stream};
use jllm_model::backend::{Backend, Model};
use jllm_model::gguf::GgufModel;
use jllm_model::hub::{self, GgufSelectionError, HttpStatusError, HuggingFaceHub};
use jllm_model::model_converter::ModelConverter;
use jllm_model::model_weights::ModelWeights;
use jllm_model::shard_provider::HubShards;
use jllm_model::{Architecture, Attention, Decoder};
use jllm_tokenizer::{ChatTemplate, GgufTokenizerError, Tokenizer};

use crate::context_budget::ContextBudget;
use crate::engine::batch_group::{BatchGroup, MixedConfig};
use crate::engine::MediaVision;
use crate::engine::{Engine, SlotBackend};
use crate::sampling::set_fast_masks;
use crate::settings::{SettingsExt, SpeculationConfig, SpeculationMode};

/// A Hub client configured from `hub.endpoint`, `hub.token` and `hub.timeout-ms`.
pub fn hub(s: &Settings) -> Result<HuggingFaceHub> {
    let timeout = s.get_long("hub.timeout-ms")?;
    let timeout = u64::try_from(timeout)
        .map_err(|_| Error::invalid(format!("hub.timeout-ms must be positive, got '{timeout}'")))?;
    HuggingFaceHub::with(s.opt("hub.endpoint")?, s.opt("hub.token")?, timeout)
}

/// Where the model comes from: a GGUF file (used as it is), or a Hugging Face safetensors checkpoint in `dir`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Source {
    pub gguf: Option<PathBuf>,
    pub dir: Option<PathBuf>,
}

/// The loaded model: the weights (memory-mapped cache or GGUF) and its engine. Close in Java's order is the drop
/// order here; [`Loaded::close`] closes the engine (the weights are released when the last `Arc` goes).
pub struct Loaded {
    pub weights: Arc<ModelWeights>,
    /// `Some` until [`Loaded::into_engine`] hands the shared engine to a server or media model. `Option` so the
    /// engine can be moved out of a type that also has a `Drop` impl without `unsafe`.
    engine: Option<Arc<Engine>>,
}

impl Loaded {
    pub fn weights(&self) -> &Arc<ModelWeights> {
        &self.weights
    }

    pub fn engine(&self) -> &Engine {
        self.engine.as_deref().expect("Loaded engine was taken")
    }

    /// The shared engine as an `Arc`, for a server's slot pool or another owner (the engine stays open until every
    /// owner drops it or closes it).
    pub fn engine_arc(&self) -> Arc<Engine> {
        self.engine.as_ref().expect("Loaded engine was taken").clone()
    }

    /// Consumes the handle, taking the engine `Arc` out without closing it on drop (for `ApiServer`, `OuteTts`).
    pub fn into_engine(mut self) -> Arc<Engine> {
        self.engine.take().expect("Loaded engine was already taken")
    }

    pub fn close(&self) {
        if let Some(e) = &self.engine {
            e.close();
        }
    }
}

impl Drop for Loaded {
    fn drop(&mut self) {
        if let Some(e) = self.engine.take() {
            e.close();
        }
        forget_paged(&self.weights);
    }
}

/// A model ready to run: architecture, tokenizer and weights, from a safetensors checkpoint or a GGUF file.
pub struct Prepared {
    pub arch: Architecture,
    pub tok: Arc<Tokenizer>,
    pub weights: Arc<ModelWeights>,
    pub dir: Option<PathBuf>,
    pub gguf: Option<PathBuf>,
}

/// The vision encoder options of the settings (`ModelLoader.visionOptions`).
#[derive(Clone, Debug, PartialEq)]
pub struct VisionOptions {
    pub backend: String,
    pub threads: i32,
    pub image_min_tokens: i32,
    pub image_max_tokens: i32,
    pub cache_mb: i32,
    pub metal_lib: Option<String>,
}

/// An opened multimodal projector, ready for `Engine::set_vision` (Java `VisionContext.open` result).
pub struct OpenedVision {
    /// The projector bound to the model's tokenizer and architecture (a `VisionContext`).
    pub vision: Arc<dyn MediaVision>,
    /// Java's `vc.describe()` line printed as `Vision: ...`.
    pub description: String,
}

/// How the loader opens a multimodal projector. `jllm-media` implements this over `VisionContext::open` (it depends
/// on `jllm-engine`, not the other way round), and registers it with [`set_vision_opener`] (`jllm_media::vision::
/// vision_context::install_loader`, called by the CLI at startup).
pub trait VisionOpener: Send + Sync {
    fn open(
        &self,
        mmproj: &Path,
        tok: Arc<Tokenizer>,
        arch: &Architecture,
        opts: &VisionOptions,
    ) -> Result<OpenedVision>;
}

type OpenerSlot = Mutex<Option<Arc<dyn VisionOpener>>>;
static VISION_OPENER: OnceLock<OpenerSlot> = OnceLock::new();

/// Registers the process-wide vision projector opener (idempotent; a later call replaces the previous opener).
pub fn set_vision_opener(opener: Arc<dyn VisionOpener>) {
    let slot = VISION_OPENER.get_or_init(|| Mutex::new(None));
    *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(opener);
}

fn vision_opener() -> Option<Arc<dyn VisionOpener>> {
    VISION_OPENER
        .get()
        .and_then(|slot| slot.lock().unwrap_or_else(|e| e.into_inner()).clone())
}

/// The static entry points of Java's `ModelLoader`.
pub struct ModelLoader;

impl ModelLoader {
    /// A Hub client configured from the `hub.*` settings.
    pub fn hub(s: &Settings) -> Result<HuggingFaceHub> {
        hub(s)
    }

    /// Decides how `model` is loaded, downloading what is missing. A name ending in `.gguf` is a local file. A
    /// repository is a GGUF one when `model.gguf-file` / `model.gguf-quant` is set, or when it has `.gguf` files
    /// and no safetensors checkpoint; a model directory that already has a `config.json` is a safetensors one
    /// without asking the Hub. Only the chosen GGUF file (and its split parts) is downloaded.
    pub fn resolve(s: &Settings, hub: &HuggingFaceHub, model: &str, file: Option<&str>, quant: Option<&str>) -> Result<Source> {
        if model.to_lowercase().ends_with(".gguf") {
            let local = std::path::absolute(Path::new(model))?;
            if !local.is_file() {
                return Err(GgufSelectionError(format!("no such GGUF file: {}", local.display())).into());
            }
            return Ok(Source { gguf: Some(local.clone()), dir: local.parent().map(Path::to_path_buf) });
        }
        let dir = PathBuf::from(s.get("model.dir")?).join(model.replace('/', "_"));
        let revision = s.get("model.revision")?;
        let forced = file.is_some() || quant.is_some();
        let safetensors = dir.join("config.json").is_file();
        if !forced && safetensors {
            return Ok(Source { gguf: None, dir: Some(dir) });
        }
        let mut local_problem: Option<String> = None;
        let local = hub::local_gguf_names(&dir)?;
        if !local.is_empty() {
            match hub::select_gguf(&local, file, quant) {
                Ok((first, parts)) => {
                    if parts.iter().all(|n| dir.join(n).is_file()) {
                        return Ok(Source { gguf: Some(dir.join(first)), dir: Some(dir) });
                    }
                }
                Err(e) => local_problem = Some(e.to_string()),
            }
        }
        let result: Result<Option<PathBuf>> = (|| {
            if !forced && !hub::is_gguf_repo(&hub.list_files(model, revision)?) {
                return Ok(None);
            }
            Ok(Some(hub.download_gguf(model, revision, &dir, file, quant)?))
        })();
        match result {
            Ok(None) => Ok(Source { gguf: None, dir: Some(dir) }),
            Ok(Some(gguf)) => Ok(Source { gguf: Some(gguf), dir: Some(dir) }),
            Err(e) => {
                if let Some(lp) = local_problem {
                    if HttpStatusError::of(&e).is_none() {
                        return Err(Error::Io(io::Error::other(format!(
                            "{lp} (the Hub could not be asked: {e})"
                        ))));
                    }
                }
                Err(e)
            }
        }
    }

    /// Downloads `model` (the selection of `model.gguf-file` / `model.gguf-quant` for a GGUF repository) without
    /// loading it: returns the GGUF file, or the directory of the safetensors checkpoint.
    pub fn download(s: &Settings, hub: &HuggingFaceHub, model: &str) -> Result<PathBuf> {
        let src = Self::resolve(s, hub, model, s.opt("model.gguf-file")?, s.opt("model.gguf-quant")?)?;
        let Some(gguf) = src.gguf else {
            return hub.download(model, s.get("model.revision")?, src.dir.as_deref().unwrap_or(Path::new(".")));
        };
        eprintln!("{}", gguf.display());
        // a vision-language repository: its multimodal projector comes with the model (vision.auto-download)
        if let Err(e) = locate_mmproj(s, Some(hub), model, &gguf) {
            eprintln!("note: {e}");
        }
        Ok(gguf)
    }

    /// Resolves `model` (a Hugging Face repository, a local `.gguf` file, or a GGUF repository narrowed by `file` /
    /// `quant`), downloads what is missing and loads its architecture, tokenizer and weights.
    pub fn prepare(s: &Settings, hub: &HuggingFaceHub, model: &str, file: Option<&str>, quant: Option<&str>) -> Result<Prepared> {
        let src = Self::resolve(s, hub, model, file, quant)?;
        if let Some(gguf) = src.gguf {
            return Self::prepare_gguf(s, hub, gguf);
        }
        let dir = src.dir.ok_or_else(|| Error::invalid("model source has neither a GGUF file nor a directory"))?;
        let revision = s.get("model.revision")?;
        if !dir.join("config.json").is_file() {
            hub.download_metadata(model, revision, &dir)?;
        }
        let arch = Architecture::load(&dir)?;
        eprintln!("Model: {arch}");
        let tok = Tokenizer::load(&dir.join("tokenizer.json"))?;
        let q = QType::parse(s.get("model.quant")?)?;
        let head = QType::parse_head(s.get("model.head-quant")?)?;
        let shards = HubShards::new(hub, model, revision, &dir, s.get_bool("model.low-disk")?);
        let identity = format!("{model}@{revision}");
        let weights = ModelWeights::load_with_head(&dir, &arch, q, head, &shards, Some(&identity), &ModelConverter)?;
        Ok(Prepared { arch, tok: Arc::new(tok), weights: Arc::new(weights), dir: Some(dir), gguf: None })
    }

    /// A GGUF file: architecture, tokenizer and weights all come from it, nothing is converted or cached.
    fn prepare_gguf(s: &Settings, hub: &HuggingFaceHub, gguf: PathBuf) -> Result<Prepared> {
        let t0 = Instant::now();
        let mut gm = GgufModel::open(&gguf)?;
        let arch = gm.architecture().clone();
        eprintln!("GGUF: {}", gm.describe());
        eprintln!("Model: {arch}");
        if let Some(warn) = gm.chat_template_warning() {
            eprintln!("warning: {warn}");
        }
        let tok = Self::gguf_tokenizer(s, hub, &gm)?;
        let tok_nanos = t0.elapsed();
        let backend_name = s.get("backend")?;
        let metal_available = jllm_metal::metal::available(&metal_open_options(s)?);
        let cpu = backend_name == "cpu" || (backend_name == "auto" && !metal_available);
        let requantized = gm.for_backend(cpu);
        if !requantized.is_empty() {
            let set = format!("[{}]", requantized.iter().map(|t| t.name()).collect::<Vec<_>>().join(", "));
            eprintln!(
                "GGUF on the CPU backend: {set} matrices are requantized to Q8_0 at load (their decode is faster on the Q8_0 kernels than in place; -Djllm.gguf.requantize=none reads them in place)"
            );
        }
        let weights = gm.weights()?;
        eprintln!(
            "Mapped {} weights (GGUF, {}, {} MB) in {}s (tokenizer {}s)",
            arch.core().architecture,
            weights.quant,
            jllm_model::jfmt::f0(weights.byte_size() as f64 / 1e6),
            jllm_metal::java::fixed(t0.elapsed().as_secs_f64(), 2),
            jllm_metal::java::fixed(tok_nanos.as_secs_f64(), 2)
        );
        Ok(Prepared { arch, tok: Arc::new(tok), weights: Arc::new(weights), dir: None, gguf: Some(gguf) })
    }

    /// The tokenizer built from the file; when its pre-tokenizer is unknown, the tokenizer.json of the original
    /// repository.
    fn gguf_tokenizer(s: &Settings, hub: &HuggingFaceHub, gm: &GgufModel) -> Result<Tokenizer> {
        match gm.tokenizer() {
            Ok(t) => Ok(t),
            Err(GgufTokenizerError::UnsupportedPreTokenizer(msg)) => {
                let Some(repo) = gm.original_repo() else {
                    return Err(Error::Io(io::Error::other(format!(
                        "{msg}; and the file names no original repository (general.base_model.0.repo_url) to take tokenizer.json from"
                    ))));
                };
                eprintln!("note: {msg}; using the tokenizer.json of {repo}");
                let tdir = PathBuf::from(s.get("model.dir")?).join("tokenizers").join(repo.replace('/', "_"));
                std::fs::create_dir_all(&tdir)?;
                hub.ensure(&repo, "main", &tdir, "tokenizer.json")?;
                let _ = hub.ensure(&repo, "main", &tdir, "tokenizer_config.json");
                // The repository's tokenizer_config.json often has no add_bos_token (Gemma 4) and its post-processor adds
                // no BOS, so a plain prompt would reach the model without one; the GGUF states what the model expects.
                if let Some(add_bos) = gm.add_bos_token() {
                    let cfg_path = tdir.join("tokenizer_config.json");
                    let mut config = if cfg_path.is_file() {
                        json::parse_object(&std::fs::read_to_string(&cfg_path)?)?
                    } else {
                        indexmap::IndexMap::new()
                    };
                    config.insert("add_bos_token".to_string(), Value::Bool(add_bos));
                    let tj = std::fs::read_to_string(tdir.join("tokenizer.json"))?;
                    let tok_json = json::parse(&tj)?;
                    Tokenizer::from_value(&tok_json, Some(&Value::Object(config)))
                } else {
                    Tokenizer::load(&tdir.join("tokenizer.json"))
                }
            }
            Err(e) => Err(e.into()),
        }
    }

    /// Loads `model` for one slot (Java's three-argument `load`).
    pub fn load(s: &Settings, hub: &HuggingFaceHub, model: &str) -> Result<Loaded> {
        Self::load_slots(s, hub, model, 1)
    }

    /// `slots`: how many engines will run on these weights, so the context budget divides the memory between their
    /// KV caches and the Metal expert placement leaves room for all of them.
    pub fn load_slots(s: &Settings, hub: &HuggingFaceHub, model: &str, slots: i32) -> Result<Loaded> {
        let p = Self::prepare(s, hub, model, s.opt("model.gguf-file")?, s.opt("model.gguf-quant")?)?;
        let loaded = (|| -> Result<Loaded> {
            let spec = Self::speculation(s, &p.arch, &p.weights)?;
            let ctx = Self::context_length(s, &p.arch, &p.weights, slots.max(1), spec.mode == SpeculationMode::Draft)?;
            let mut batch_size = Self::batch(s, &p.arch)?;
            if Self::mixed_wanted(s, &p.arch)? {
                batch_size += s.get_int("engine.mixed-reserve")?;
            }
            // the draft model first, on the same device (Java loads it before the target's backend)
            let draft = if spec.mode == SpeculationMode::Draft {
                Some(Self::load_draft(s, hub, &p.tok, &p.arch, ctx)?)
            } else {
                None
            };
            let model_backend = match Self::new_backend(s, &p.arch, &p.weights, ctx, slots.max(1), true) {
                Ok(m) => m,
                Err(e) => {
                    if let Some(mut d) = draft {
                        d.close();
                    }
                    return Err(e);
                }
            };
            let backend = Self::batched(s, &p.weights, Backend::new(model_backend)?)?;
            let kv = KvDtype::parse(s.get("backend.kv-dtype")?)?;
            let q4 = if kv == KvDtype::Q4 {
                format!(" recent={}", s.get_int("backend.kv-q4-recent")?)
            } else {
                String::new()
            };
            let q8 = if kv == KvDtype::Q8 && s.get_bool("backend.kv-q8-rotate")? {
                " rotated keys".to_string()
            } else {
                String::new()
            };
            eprintln!("Backend: {}, ctx={}, batch={}, kv={}{}{}", backend.name(), ctx, batch_size, kv, q4, q8);
            let eos = Self::eos_ids(p.dir.as_deref(), &p.tok, &p.arch)?;
            let fmt = Self::chat_format(&p, &p.arch, &p.tok)?;
            let engine = Arc::new(
                Engine::builder(backend, p.tok.clone(), p.arch.core(), &eos)
                    .queue_timeout_ms(s.get_long("server.queue-timeout-ms")? as u64)
                    .template(fmt)
                    .build()
                    .map_err(engine_error)?,
            );
            Self::constraints(s, &engine)?;
            if spec.mode != SpeculationMode::Off {
                let has_draft = spec.mode == SpeculationMode::Draft;
                if engine
                    .enable_speculation(speculator_config(&spec), draft)
                    .map_err(engine_error)?
                {
                    let mut msg = format!(
                        "Speculative decoding: {}",
                        spec.mode.name().to_lowercase()
                    );
                    if spec.mode == SpeculationMode::Mtp {
                        msg.push_str(", the model's own multi-token-prediction head, one draft token per pass");
                    } else {
                        msg.push_str(&format!(", up to {} tokens per pass", spec.k));
                    }
                    if has_draft {
                        msg.push_str(&format!(", draft {}", s.get("engine.draft-model")?));
                    }
                    eprintln!("{msg}");
                }
            }
            let prompt_cache_mb = s.get_long("engine.prompt-cache-mb")?;
            if prompt_cache_mb < 0 {
                return Err(Error::invalid(format!(
                    "engine.prompt-cache-mb must be 0 (off) .. 1048576, got '{prompt_cache_mb}'"
                )));
            }
            // Java attaches a PromptCache to the engine; in Rust render_chat takes a `PromptCache` argument from the
            // caller (see Engine::render_chat), so the loader does not own one.
            Self::attach_vision(s, hub, model, &p, &engine)?;
            Ok(Loaded { weights: p.weights.clone(), engine: Some(engine) })
        })();
        if loaded.is_err() {
            forget_paged(&p.weights);
        }
        loaded
    }

    /// Gives `engine` eyes when its GGUF model has a multimodal projector next to it (`model.mmproj`, or an
    /// `mmproj*.gguf` in the same folder / repository; docs/20). A projector named explicitly and failing is an error;
    /// one found automatically that does not fit the model is only reported, as in Java.
    fn attach_vision(s: &Settings, hub: &HuggingFaceHub, model: &str, p: &Prepared, engine: &Engine) -> Result<()> {
        let Some(gguf) = &p.gguf else { return Ok(()) };
        if !s.get_bool("vision.enabled")? {
            return Ok(());
        }
        let Some(mm) = locate_mmproj(s, Some(hub), model, gguf)? else {
            return Ok(());
        };
        let opts = Self::vision_options(s)?;
        let opened = match vision_opener() {
            Some(opener) => opener.open(&mm, p.tok.clone(), &p.arch, &opts),
            None => Err(Error::Unsupported(
                "no multimodal projector loader is registered (call jllm_media::vision::vision_context::install_loader)"
                    .into(),
            )),
        };
        match opened {
            Ok(v) => {
                engine.set_vision(Some(v.vision), true);
                eprintln!("Vision: {}", v.description);
                Ok(())
            }
            Err(e) => {
                if s.opt("model.mmproj")?.is_some() {
                    return Err(e);
                }
                let name = mm.file_name().and_then(|n| n.to_str()).unwrap_or("");
                eprintln!(
                    "warning: the projector {name} next to the model cannot be used, loading it as a text model: {e}"
                );
                Ok(())
            }
        }
    }

    /// The vision encoder options of the settings.
    pub fn vision_options(s: &Settings) -> Result<VisionOptions> {
        let mut backend = s.get("vision.backend")?.to_string();
        if backend == "auto" {
            backend = s.get("backend")?.to_string();
        }
        Ok(VisionOptions {
            backend,
            threads: s.get_int("backend.threads")?,
            image_min_tokens: s.get_int("vision.image-min-tokens")?,
            image_max_tokens: s.get_int("vision.image-max-tokens")?,
            cache_mb: s.get_int("vision.cache-mb")?,
            metal_lib: s.opt("backend.metal.lib")?.map(str::to_string),
        })
    }

    /// True if `backend.ctx` holds a number (not `auto`).
    pub fn explicit_ctx(s: &Settings) -> Result<bool> {
        Ok(!s.get("backend.ctx")?.trim().eq_ignore_ascii_case("auto"))
    }

    /// The context length (positions per slot): `backend.ctx` when it is a number, otherwise [`ContextBudget`]
    /// sizes it from the memory free for the KV caches (`backend.ctx=auto`, the default), up to
    /// `backend.ctx-max`, and logs the choice and its arithmetic.
    pub fn context_length(
        s: &Settings,
        arch: &Architecture,
        weights: &ModelWeights,
        slots: i32,
        draft: bool,
    ) -> Result<i32> {
        if Self::explicit_ctx(s)? {
            return s.get_int("backend.ctx");
        }
        let p = ContextBudget::for_model(s, arch, weights, slots.max(1), draft)?;
        eprintln!(
            "Context: {}; KV cache {} GB per slot",
            p.describe(),
            jllm_metal::java::fixed(p.kv_bytes() as f64 / 1e9, 2)
        );
        Ok(p.ctx)
    }

    /// Gemma 3: the tokens of one picture (docs/20.12); `backend.batch` at its default is raised to this.
    pub const GEMMA3_PICTURE_BATCH: i32 = 256;
    /// Prefill chunk of `backend.batch=auto` for mixture-of-experts models.
    pub const MOE_BATCH: i32 = 256;
    /// Prefill chunk of `backend.batch=auto` everywhere else (the CPU backends, Mamba, dense Qwen3-Next).
    pub const DEFAULT_BATCH: i32 = 64;

    /// Prefill chunk of `backend.batch=auto` for dense decoders on Metal (Java `jllm.metal.autoBatch`, env here).
    pub fn metal_dense_batch() -> i32 {
        std::env::var("JLLM_METAL_AUTO_BATCH")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
            .unwrap_or(256)
    }

    /// True if `backend.batch` holds a number (not `auto`).
    pub fn explicit_batch(s: &Settings) -> Result<bool> {
        Ok(!s.get("backend.batch")?.trim().eq_ignore_ascii_case("auto"))
    }

    /// Tokens per prefill chunk: `backend.batch` when it is a number; with `auto` (the default) a mixture-of-experts
    /// model takes [`MOE_BATCH`], a dense decoder on Metal [`metal_dense_batch`], anything else [`DEFAULT_BATCH`].
    pub fn batch(s: &Settings, arch: &Architecture) -> Result<i32> {
        if Self::explicit_batch(s)? {
            return s.get_int("backend.batch");
        }
        let moe = matches!(arch, Architecture::Decoder(d) if d.any_moe())
            || matches!(arch, Architecture::Qwen3Next(q) if q.any_moe())
            || matches!(arch, Architecture::Hybrid(h) if h.any_moe());
        let metal = Self::resolve_backend(s)? == "metal" && matches!(arch, Architecture::Decoder(_));
        let auto = if moe {
            Self::MOE_BATCH
        } else if metal {
            Self::metal_dense_batch()
        } else {
            Self::DEFAULT_BATCH
        };
        if arch.core().model_type.starts_with("gemma3") {
            return Ok(auto.max(Self::GEMMA3_PICTURE_BATCH));
        }
        Ok(auto)
    }

    /// `backend`: cpu or metal, where auto means metal when the Metal library is available.
    pub fn resolve_backend(s: &Settings) -> Result<String> {
        let name = s.get("backend")?;
        Ok(if name == "auto" {
            let opts = metal_open_options(s)?;
            if jllm_metal::metal::available(&opts) { "metal" } else { "cpu" }.to_string()
        } else {
            name.to_string()
        })
    }

    /// The speculation settings for this model: prompt lookup by default; a model with a multi-token-prediction
    /// head drafts with it unless `engine.speculative` was set explicitly.
    pub fn speculation(s: &Settings, _arch: &Architecture, weights: &ModelWeights) -> Result<SpeculationConfig> {
        let spec = s.speculation()?;
        if weights.mtp.is_some() && s.source("engine.speculative")? == "default" {
            return SpeculationConfig::new(SpeculationMode::Mtp, spec.k, spec.ngram_max, spec.ngram_min, spec.window);
        }
        Ok(spec)
    }

    /// The constrained decoding settings: `engine.jump-forward` for this engine and `engine.constraint-masks` for
    /// every constraint of the process.
    pub fn constraints(s: &Settings, engine: &Engine) -> Result<()> {
        engine.set_jump_forward(s.get_bool("engine.jump-forward")?);
        set_fast_masks(s.get_bool("engine.constraint-masks")?);
        Ok(())
    }

    /// Whether the slots of `weights` use the paged KV cache: `backend.kv-paged` true / false as given; with `auto`
    /// (the default) when the model was loaded with two or more slots (the first call, [`load_slots`](Self::load_slots),
    /// knows the slot count and decides for the model; [`extra_engine`](Self::extra_engine) finds the decision again),
    /// else the flat cache.
    pub fn paged(s: &Settings, weights: Option<&ModelWeights>, slots: i32) -> Result<bool> {
        let v = s.get("backend.kv-paged")?.trim().to_lowercase();
        if v == "true" || v == "false" {
            return Ok(v == "true");
        }
        let Some(w) = weights else { return Ok(slots >= 2) };
        let key = w as *const ModelWeights as usize;
        let map = PAGED.get_or_init(|| Mutex::new(HashMap::new()));
        let mut m = map.lock().unwrap_or_else(|e| e.into_inner());
        Ok(*m.entry(key).or_insert(slots >= 2))
    }

    /// The tiered KV storage settings, or `None` when `backend.kv-tier` is off.
    pub fn tier_config(s: &Settings) -> Result<Option<KvTierConfig>> {
        if !s.get_bool("backend.kv-tier")? {
            return Ok(None);
        }
        let d = s.get("backend.kv-tier-dir")?.trim();
        let dir = if d.is_empty() {
            let home = std::env::var("HOME").unwrap_or_default();
            PathBuf::from(home).join(".cache").join("jllm").join("kv-tier")
        } else {
            PathBuf::from(d)
        };
        Ok(Some(KvTierConfig::new(
            s.get_long("backend.kv-hot-mb")?.wrapping_mul(1_000_000),
            s.get_long("backend.kv-host-mb")?.wrapping_mul(1_000_000),
            Some(jllm_kv::Format::parse(s.get("backend.kv-disk-format")?)?),
            s.get_bool("backend.kv-prefetch")?,
            s.get_bool("backend.memory-plan")?,
            Some(Stream::parse(s.get("backend.kv-stream")?)?),
            Some(dir),
        )?))
    }

    /// Whether `engine.scheduler=mixed` applies to this model (docs/25): grouped-query attention with a cache that can
    /// be paged (not q4), batched decoding on. Other models keep the slots scheduler.
    pub fn mixed_wanted(s: &Settings, arch: &Architecture) -> Result<bool> {
        if !s.get("engine.scheduler")?.trim().eq_ignore_ascii_case("mixed") || !s.get_bool("engine.batch-decode")? {
            return Ok(false);
        }
        let Architecture::Decoder(d) = arch else { return Ok(false) };
        if !d.uniform_shape() || d.attention().as_gqa().is_none() {
            return Ok(false);
        }
        Ok(KvDtype::parse(s.get("backend.kv-dtype")?)? != KvDtype::Q4)
    }

    /// The mixed-pass settings of `s` (`BatchGroup.MixedConfig`).
    pub fn mixed_config(s: &Settings) -> Result<MixedConfig> {
        Ok(MixedConfig {
            budget: s.get_int("engine.pass-budget")?,
            reserve: s.get_int("engine.mixed-reserve")?,
            min_chunk: 16,
            age_promote: s.get_long("engine.age-promote-ms")?.saturating_mul(1_000_000),
            background_cap: s.get_int("engine.background-chunk-cap")?,
        })
    }

    /// The batch group of `weights`, or `None` with `engine.batch-decode` off (Gemma 4's per-layer head shapes keep
    /// one cache per layer shape: no shared batched pass).
    fn group(s: &Settings, weights: &Arc<ModelWeights>) -> Result<Option<BatchGroup>> {
        if let Architecture::Decoder(d) = &weights.arch
            && !d.uniform_shape()
        {
            return Ok(None);
        }
        if !s.get_bool("engine.batch-decode")? {
            return Ok(None);
        }
        let priority_order = s.get_bool("engine.priority-order")?;
        let key = Arc::as_ptr(weights) as usize;
        let map = GROUPS.get_or_init(|| Mutex::new(HashMap::new()));
        let mut m = map.lock().unwrap_or_else(|e| e.into_inner());
        Ok(Some(
            m.entry(key)
                .or_insert_with(|| BatchGroup::with_priority_order(priority_order))
                .clone(),
        ))
    }

    /// `backend` as a member of its weights' batch group, or as it is when batching is off (Java `batched`).
    fn batched(s: &Settings, weights: &Arc<ModelWeights>, backend: Backend) -> Result<SlotBackend> {
        let Some(group) = Self::group(s, weights)? else {
            return Ok(backend.into());
        };
        let wanted = Self::mixed_wanted(s, &weights.arch)?;
        if wanted && backend.slot().kv_sequence().is_some() && !group.mixed() {
            group.enable_mixed(Self::mixed_config(s)?);
        }
        let reserve = if wanted {
            usize::try_from(s.get_int("engine.mixed-reserve")?).unwrap_or(0)
        } else {
            0
        };
        Ok(group.join_with_reserve(backend, reserve).into())
    }

    /// Another engine on the weights of `l`: its own backend and KV cache, the same tokenizer, template, stop tokens
    /// and queue timeout. Prompt-lookup / MTP speculation carries over; a draft model does not (it would need its own
    /// copy). The vision encoder is shared (`owns = false`; the first engine closes it).
    pub fn extra_engine(s: &Settings, l: &Loaded) -> Result<Engine> {
        let first = l.engine();
        // Java builds another backend on the same weights; in the Model / SlotState split the shared model (weights,
        // thread pool, rope tables) is one object and a new engine only takes a fresh slot of it (this is also what
        // lets Engine::adopt_prefix see the same `Arc<dyn Model>` and copy a prefix between slots).
        let backend = Self::batched(s, &l.weights, Backend::new(first.model().clone())?)?;
        let eos: Vec<i32> = first.stop_token_ids().iter().copied().collect();
        let e = Engine::builder(backend, first.tokenizer().clone(), l.weights.arch.core(), &eos)
            .queue_timeout_ms(first.queue_timeout_ms())
            .template(first.template().clone())
            .build()
            .map_err(engine_error)?;
        Self::constraints(s, &e)?;
        let spec = Self::speculation(s, &l.weights.arch, &l.weights)?;
        if matches!(spec.mode, SpeculationMode::Ngram | SpeculationMode::Mtp) {
            e.enable_speculation(speculator_config(&spec), None)
                .map_err(engine_error)?;
        }
        e.set_vision(first.vision(), false);
        Ok(e)
    }

    /// Loads the draft model of `engine.draft-model` (Java `ModelLoader.loadDraft`): a safetensors repository, a
    /// GGUF repository with a single file, or a local `.gguf`, on the same backend type. It must share the target's
    /// tokenizer.
    fn load_draft(
        s: &Settings,
        hub: &HuggingFaceHub,
        target_tok: &Tokenizer,
        target_arch: &Architecture,
        ctx: i32,
    ) -> Result<super::engine::draft::DraftModel> {
        let repo = s.get("engine.draft-model")?;
        let p = Self::prepare(s, hub, repo, None, None)?;
        let unsupported = |a: &Architecture| {
            matches!(a, Architecture::Mamba(_) | Architecture::Qwen3Next(_) | Architecture::Hybrid(_))
        };
        if unsupported(&p.arch) || unsupported(target_arch) {
            return Err(Error::invalid(
                "engine.draft-model: speculation needs attention (KV cache) models",
            ));
        }
        eprintln!("Draft model: {}", p.arch);
        let probe = "Hello, world! The quick brown fox \u{00e9}\u{4e2d} 123\n\tdef f(x): return x";
        if p.tok.vocab_size() != target_tok.vocab_size() || p.tok.encode(probe) != target_tok.encode(probe) {
            return Err(Error::invalid(format!(
                "engine.draft-model {repo} does not share the target's tokenizer"
            )));
        }
        let backend_model = Self::new_backend(s, &p.arch, &p.weights, ctx, 1, false)?;
        let backend = Backend::new(backend_model)?;
        eprintln!("Draft backend: {}", backend.name());
        Ok(super::engine::draft::DraftModel::new(
            backend,
            p.arch.core().vocab_size,
            None,
        ))
    }

    /// A backend on `weights` with a context length decided (`backend.ctx=auto` resolved once per model).
    pub fn create_backend(s: &Settings, arch: &Architecture, weights: &Arc<ModelWeights>) -> Result<Backend> {
        let ctx = Self::context_length(s, arch, weights, 1, false)?;
        Self::create_backend_with_ctx(s, arch, weights, ctx)
    }

    /// As above with the context length decided.
    pub fn create_backend_with_ctx(s: &Settings, arch: &Architecture, weights: &Arc<ModelWeights>, ctx: i32) -> Result<Backend> {
        let model = Self::new_backend(s, arch, weights, ctx, 1, false)?;
        Backend::new(model)
    }

    /// The sparse decode attention settings (docs/27); the switch also needs the paged cache, which it turns on.
    pub fn sparse(s: &Settings) -> Result<KvSparse> {
        let on = s.get_bool("backend.kv-sparse")?;
        if on
            && !s.get("backend.kv-paged")?.trim().eq_ignore_ascii_case("true")
            && !SPARSE_NOTED.load(Ordering::Relaxed)
        {
            SPARSE_NOTED.store(true, Ordering::Relaxed);
            eprintln!("note: backend.kv-sparse needs the paged KV cache, which it turns on (backend.kv-paged)");
        }
        KvSparse::new(
            on,
            s.get_int("backend.kv-sparse-blocks")?,
            s.get_int("backend.kv-sparse-sink")?,
            s.get_int("backend.kv-sparse-window")?,
            s.get_int("backend.kv-sparse-dense-layers")?,
        )
    }

    /// `backend.cpu.int8-activations`: `true` / `false` as given, `auto` = on (the Rust kernels are native and
    /// the JIT probe of Java's `CpuMatmul.int8Faster` is not ported, docs/05 §5.7).
    pub fn int8_activations(setting: &str) -> Result<bool> {
        match setting.trim().to_lowercase().as_str() {
            "true" => Ok(true),
            "false" => Ok(false),
            "auto" => Ok(true),
            _ => Err(Error::invalid(format!(
                "backend.cpu.int8-activations must be auto, true or false, got '{setting}'"
            ))),
        }
    }

    /// `backend.cpu.batch-int8-rows`: a number 0..=64 as given, or `auto` = [`jllm_cpu::matmul::BATCH_DEFAULT`] (3).
    /// Java probes the pass sizes on the model (`CpuMatmul.batchRows`); the Rust kernels are native and keep the
    /// measured default of Java's 4-core reference until the probe is ported (docs/05 §5.7).
    pub fn batch_int8_rows(s: &Settings) -> Result<usize> {
        let v = s.get("backend.cpu.batch-int8-rows")?.trim();
        if v.eq_ignore_ascii_case("auto") {
            return Ok(jllm_cpu::matmul::BATCH_DEFAULT);
        }
        let rows = v
            .parse::<i64>()
            .map_err(|_| Error::invalid(format!("backend.cpu.batch-int8-rows must be auto or 0 (off) .. 64, got '{v}'")))?;
        if !(0..=64).contains(&rows) {
            return Err(Error::invalid(format!("backend.cpu.batch-int8-rows must be auto or 0 (off) .. 64, got '{v}'")));
        }
        Ok(rows as usize)
    }

    /// The end-of-sequence ids: the architecture's, `generation_config.json`'s, and the family stop tokens.
    pub fn eos_ids(dir: Option<&Path>, tok: &Tokenizer, arch: &Architecture) -> Result<Vec<i32>> {
        let mut ids: BTreeSet<i32> = arch.core().eos_token_ids.iter().copied().collect();
        if let Some(dir) = dir {
            let gen_file = dir.join("generation_config.json");
            if gen_file.is_file() {
                let map = json::parse_object(&std::fs::read_to_string(&gen_file)?)?;
                if let Some(eos) = map.get("eos_token_id") {
                    match eos {
                        Value::Null => {}
                        Value::Long(_) | Value::Double(_) | Value::Float(_) => {
                            ids.insert(eos_to_i32(eos).expect("number"));
                        }
                        Value::Array(items) => {
                            for o in items {
                                if let Some(n) = eos_to_i32(o) {
                                    ids.insert(n);
                                } else {
                                    return Err(Error::invalid(format!(
                                        "{}: eos_token_id must be an integer or a list of integers, found {}",
                                        gen_file.display(),
                                        json::write(o)
                                    )));
                                }
                            }
                        }
                        other => {
                            return Err(Error::invalid(format!(
                                "{}: eos_token_id must be an integer or a list of integers, found {}",
                                gen_file.display(),
                                json::write(other)
                            )));
                        }
                    }
                }
            }
        }
        // Family stop tokens: ChatML (Qwen), Llama 3 end-of-turn / end-of-text, Mistral / Llama 2 </s>.
        for name in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "</s>"] {
            let id = tok.token_id(name);
            if id >= 0 {
                ids.insert(id);
            }
        }
        Ok(ids.into_iter().collect())
    }

    /// The chat format of the model; a GGUF of a family whose model_type is shared with another one asks by its own
    /// name (`qwen3vl`).
    fn chat_format(p: &Prepared, arch: &Architecture, tok: &Tokenizer) -> Result<jllm_tokenizer::chat_template::Format> {
        if let Some(gguf) = &p.gguf {
            if let Ok(f) = GgufFile::open(gguf) {
                let name = f.str("general.architecture", "");
                if name == "qwen3vl" {
                    return ChatTemplate::for_model_type_with(name, Some(tok));
                }
            }
        }
        ChatTemplate::for_model_type_with(&arch.core().model_type, Some(tok))
    }

    /// A backend on `weights`, which stay open whatever happens (they may be shared). `member`: the backend will
    /// join its weights' batch group (engine.batch-decode) and share the paged pool of the model.
    fn new_backend(s: &Settings, arch: &Architecture, weights: &Arc<ModelWeights>, ctx: i32, slots: i32, member: bool) -> Result<Arc<dyn Model>> {
        let mut batch_size = Self::batch(s, arch)?;
        if member && Self::mixed_wanted(s, arch)? {
            batch_size += s.get_int("engine.mixed-reserve")?; // room for riders of a full prefill chunk (BatchGroup.Member hides it)
        }
        let backend_name = Self::resolve_backend(s)?;
        let threads_setting = s.get_int("backend.threads")?;
        let threads = if threads_setting > 0 {
            threads_setting as usize
        } else {
            std::thread::available_parallelism().map_or(1, |n| n.get())
        };
        // Java `ModelLoader.newBackend`: before any CPU matmul exists, apply the process-wide few-rows setting and
        // resolve the int8-activations probe on these weights (cached per weights like Java's WeakHashMaps).
        let int8_setting = s.get("backend.cpu.int8-activations")?.to_string();
        let few_setting = s.get("backend.cpu.batch-int8-rows")?.trim().to_string();
        if !few_setting.eq_ignore_ascii_case("auto")
            || (backend_name == "cpu" && !int8_setting.trim().eq_ignore_ascii_case("false"))
        {
            let rows = if few_setting.eq_ignore_ascii_case("auto") {
                jllm_cpu::probe::batch_rows(weights, threads)
            } else {
                few_setting.parse::<usize>().map_err(|_| {
                    Error::invalid(format!("backend.cpu.batch-int8-rows must be auto or 0 (off) .. 64, got '{}'", few_setting))
                })?
            };
            jllm_cpu::CpuModel::configure_batch_int8_rows(rows);
        }
        let int8 = match int8_setting.trim().to_lowercase().as_str() {
            "true" => true,
            "false" => false,
            "auto" => jllm_cpu::probe::int8_faster(weights, threads),
            _ => {
                return Err(Error::invalid(format!(
                    "backend.cpu.int8-activations must be auto, true or false, got '{int8_setting}'"
                )));
            }
        };
        let kv_dtype = KvDtype::parse(s.get("backend.kv-dtype")?)?;
        jllm_kv::dtype::set_q4_recent(s.get_int("backend.kv-q4-recent")?)?;
        jllm_kv::dtype::set_q8_rotate(s.get_bool("backend.kv-q8-rotate")?);
        KvSparse::set(Self::sparse(s)?);
        let mamba = matches!(arch, Architecture::Mamba(_));
        let qwen_next = matches!(arch, Architecture::Qwen3Next(_));
        let hybrid = matches!(arch, Architecture::Hybrid(_));
        if member
            && (Self::paged(s, Some(weights), slots)? || s.get_bool("backend.kv-sparse")?)
            && (mamba || qwen_next)
        {
            eprintln!(
                "note: backend.kv-paged does not apply to {}: a recurrent state is a function of every earlier token and cannot be shared per block, so the flat cache is used",
                if mamba { "Mamba" } else { "Qwen3-Next / Qwen3.5" }
            );
        }
        if member
            && s.get("backend.kv-paged")?.trim().eq_ignore_ascii_case("true")
            && hybrid
        {
            eprintln!(
                "note: backend.kv-paged does not apply to the attention / state-space hybrids (Granite 4, Nemotron-H, Jamba): a recurrent state cannot be shared per block, so the flat cache is used"
            );
        }
        if mamba && kv_dtype != KvDtype::F32 {
            eprintln!("note: backend.kv-dtype={kv_dtype} is ignored for a Mamba model (it has no KV cache)");
        }
        let open_opts = metal_open_options(s)?;
        let ctx_usize = usize::try_from(ctx).map_err(|_| Error::invalid(format!("bad context length {ctx}")))?;
        let max_batch = usize::try_from(batch_size).map_err(|_| Error::invalid(format!("bad batch size {batch_size}")))?;
        // C7 / X4: Mamba, attention-state-space hybrids and Qwen3-Next on the CPU or Metal.
        if qwen_next || hybrid || mamba {
            if backend_name == "metal" {
                if qwen_next {
                    let model = jllm_metal::Qwen3NextMetalBackend::new(weights.clone(), ctx_usize, max_batch, &open_opts, kv_dtype)?;
                    return Ok(Arc::new(model));
                }
                if hybrid {
                    let model = jllm_metal::HybridMetalBackend::new(weights.clone(), ctx_usize, max_batch, &open_opts, kv_dtype)?;
                    return Ok(Arc::new(model));
                }
                let model = jllm_metal::MambaMetalBackend::new(weights.clone(), ctx_usize, max_batch, &open_opts)?;
                return Ok(Arc::new(model));
            }
            if backend_name != "cpu" {
                return Err(Error::invalid(format!("unknown backend '{backend_name}' (cpu|metal|auto)")));
            }
            let deterministic = std::env::var("JLLM_CPU_DETERMINISTIC")
                .is_ok_and(|v| v.eq_ignore_ascii_case("true"));
            let opts = CpuOptions {
                ctx: ctx_usize,
                max_batch,
                threads,
                kv_dtype,
                int8,
                deterministic,
            };
            let model = CpuModel::new(weights.clone(), opts)?;
            return Ok(Arc::new(model));
        }
        let Architecture::Decoder(_dec) = arch else {
            return Err(Error::invalid(format!("this architecture ({}) is not a decoder model", arch.core().architecture)));
        };
        let mut tier = if member { Self::tier_config(s)? } else { None };
        if let Some(t) = &tier
            && backend_name == "metal"
            && t.hot_bytes == 0
            && !t.plan
        {
            // no budget given and no planner: the hot tier is the GPU's free share, as backend.ctx=auto reckons it
            let ws = jllm_metal::memory::working_set(&open_opts).min(i64::MAX as u64) as i64;
            if ws > 0 {
                let resident = jllm_metal::ledger::DeviceLedger::global().total().min(i64::MAX as u64) as i64;
                let wbytes = weights.byte_size().min(i64::MAX as u64) as i64;
                let reserve = (512i64 << 20).max(ws / 32);
                let free = (ws - resident - wbytes - reserve).max(0);
                tier = Some(t.with_hot_bytes((crate::context_budget::share() * free as f64).max(0.0) as u64));
            }
        }
        let planned = backend_name == "metal" && tier.as_ref().is_some_and(|t| t.plan && t.hot_bytes == 0);
        let block_tokens = usize::try_from(s.get_int("backend.kv-block")?)
            .map_err(|_| Error::invalid(format!("bad KV block size {}", s.get_int("backend.kv-block").unwrap_or(0))))?;
        let stream_kv = match &tier {
            Some(t) if backend_name == "metal" => {
                if planned {
                    if t.stream != Stream::Force {
                        plan_streams(weights, ctx_usize, slots.max(1) as usize, max_batch, kv_dtype, &open_opts, t)
                    } else {
                        jllm_metal::MetalBackend::kv_bytes_per_position(weights, kv_dtype) > 0
                    }
                } else {
                    jllm_metal::MetalBackend::streams_kv(weights, ctx_usize, kv_dtype, block_tokens, t)
                }
            }
            _ => false,
        };
        if planned && !stream_kv {
            if let Some(t) = &tier {
                let per_pos = jllm_metal::MetalBackend::kv_bytes_per_position(weights, kv_dtype);
                if per_pos > 0 {
                    // the planner's hot cap starts small and grows as contexts do
                    let positions = (i64::from(slots.max(1)) * i64::from(ctx.max(0))).clamp(0, 8192) as u64;
                    tier = Some(t.with_hot_bytes(positions.saturating_mul(per_pos)));
                }
            }
        }
        if backend_name == "metal" {
            let pool = if member && !stream_kv {
                Self::kv_pool(s, weights, kv_dtype, ctx, slots, true, tier.as_ref(), &open_opts)?
            } else {
                None
            };
            let model_tier = if stream_kv {
                tier.map(|t| t.with_stream(Stream::Force))
            } else {
                tier
            };
            let split_layers = jllm_metal::MoeSplit::parse_layers(s.get("backend.metal.cpu-moe")?)
                .map_err(|e| Error::invalid(format!("backend.metal.cpu-moe {e}")))?;
            let split = jllm_metal::MoeSplit::with(split_layers, threads, int8, None, slots.max(1) as usize);
            let mut opts = jllm_metal::MetalOptions::new(ctx_usize, max_batch, kv_dtype);
            opts.open = open_opts;
            opts.tier = model_tier;
            opts.pool = pool;
            opts.split = split;
            let model = jllm_metal::MetalBackend::new(weights.clone(), opts)?;
            return Ok(Arc::new(model));
        }
        if backend_name != "cpu" {
            return Err(Error::invalid(format!("unknown backend '{backend_name}' (cpu|metal|auto)")));
        }
        let pool = if member {
            Self::kv_pool(s, weights, kv_dtype, ctx, slots, false, tier.as_ref(), &open_opts)?
        } else {
            None
        };
        let deterministic = std::env::var("JLLM_CPU_DETERMINISTIC")
            .is_ok_and(|v| v.eq_ignore_ascii_case("true"));
        let opts = CpuOptions {
            ctx: ctx_usize,
            max_batch,
            threads,
            kv_dtype,
            int8,
            deterministic,
        };
        let model = if pool.is_some() {
            CpuModel::new_with_pool(weights.clone(), opts, pool)?
        } else {
            CpuModel::new(weights.clone(), opts)?
        };
        Ok(Arc::new(model))
    }

    /// The shared KV pool of `weights` when paged / sparse / tiered storage is wanted (`ModelLoader.kvPool`), or
    /// `None` with Java's note when the model cannot use one. A created pool lives in `weights.kv_pools` and is shared by
    /// every slot of the model.
    #[allow(clippy::too_many_arguments)]
    fn kv_pool(
        s: &Settings,
        weights: &Arc<ModelWeights>,
        kv_dtype: KvDtype,
        ctx: i32,
        slots: i32,
        metal: bool,
        tier: Option<&KvTierConfig>,
        open_opts: &jllm_metal::OpenOptions,
    ) -> Result<Option<Arc<KvPool>>> {
        let wanted = Self::paged(s, Some(weights), slots)?
            || Self::mixed_wanted(s, &weights.arch)?
            || s.get_bool("backend.kv-sparse")?
            || tier.is_some();
        if !wanted {
            return Ok(None);
        }
        if let Architecture::Decoder(dec) = &weights.arch {
            if !dec.uniform_shape() {
                eprintln!(
                    "note: backend.kv-paged does not apply to Gemma 4's per-layer attention head shapes: the flat KV cache is used"
                );
                return Ok(None);
            }
            if any_special(dec, ctx) {
                eprintln!(
                    "note: backend.kv-paged does not apply to attention sinks, chunked attention or attention temperature (gpt-oss, Llama 4): their attention kernels read the flat cache, so it is used"
                );
                return Ok(None);
            }
        }
        let ctx_usize = usize::try_from(ctx).map_err(|_| Error::invalid(format!("bad context length {ctx}")))?;
        let slots_usize = usize::try_from(slots.max(1)).unwrap_or(1);
        let block = usize::try_from(s.get_int("backend.kv-block")?)
            .map_err(|_| Error::invalid(format!("bad KV block size {}", s.get_int("backend.kv-block").unwrap_or(0))))?;
        let pool_tokens = s.get_long("backend.kv-pool-tokens")?;
        let q8_rot = kv_dtype == KvDtype::Q8 && jllm_kv::dtype::q8_rotate();
        let sparse = KvSparse::get().enabled;
        let tier_key = tier
            .map(|t| format!("|tier={},{},{}", t.hot_bytes, t.host_bytes, t.disk_format))
            .unwrap_or_default();
        let key = format!(
            "{}|{}{}|{}|{}|{}{}{}",
            if metal { "metal" } else { "cpu" },
            kv_dtype,
            if q8_rot { "r" } else { "" },
            block,
            ctx_usize,
            pool_tokens,
            if sparse { "|sparse" } else { "" },
            tier_key
        );
        let pool = weights.kv_pools.get_result(&key, || -> Result<Option<Arc<KvPool>>> {
            if metal {
                jllm_metal::MetalBackend::new_kv_pool(
                    weights,
                    ctx_usize,
                    slots_usize,
                    kv_dtype,
                    block,
                    u64::try_from(pool_tokens.max(0)).unwrap_or(0),
                    open_opts,
                    tier,
                )
            } else {
                let hot = tier.map(|t| t.hot_bytes);
                let dir = tier.and_then(|t| t.dir.as_deref());
                jllm_cpu::CpuModel::new_kv_pool_with_tier(
                    weights,
                    ctx_usize,
                    slots_usize,
                    kv_dtype,
                    block,
                    pool_tokens,
                    jllm_kv::dtype::q8_rotate(),
                    hot,
                    dir,
                )
            }
        })?;
        let Some(pool) = pool else {
            eprintln!(
                "note: {} is not available for this model on {} ({}), using the flat KV cache",
                if tier.is_some() { "backend.kv-tier" } else { "backend.kv-paged" },
                if metal { "Metal" } else { "the CPU" },
                if kv_dtype == KvDtype::Q4 { "q4 cache" } else { "latent attention" }
            );
            return Ok(None);
        };
        pool.set_sharing(s.get_bool("backend.kv-prefix-share")?);
        if let Some(t) = tier {
            pool.set_prefetch(t.prefetch);
            if pool.spill().is_none() {
                if let Some(dir) = t.dir.as_deref() {
                    let fp = format!(
                        "{}|{}|{}|{}",
                        weights.arch,
                        s.get("model.quant")?,
                        weights.byte_size(),
                        kv_dtype
                    );
                    let max_gb = s.get_long("backend.kv-tier-max-gb")?;
                    let max_bytes = u64::try_from(max_gb.max(0)).unwrap_or(0).saturating_mul(1_000_000_000);
                    if let Err(e) = jllm_kv::tier::attach(&pool, t, &fp, &dir.join("blocks"), max_bytes) {
                        eprintln!("warning: no block store for the KV tiers in {}: {e}", dir.display());
                    }
                }
            }
        }
        Ok(Some(pool))
    }
}

/// Converts the validated settings record into the engine's speculator configuration.
fn speculator_config(spec: &SpeculationConfig) -> crate::engine::speculator::Config {
    use crate::engine::speculator::{Config, Mode};
    let mode = match spec.mode {
        SpeculationMode::Off => Mode::Off,
        SpeculationMode::Ngram => Mode::Ngram,
        SpeculationMode::Draft => Mode::Draft,
        SpeculationMode::Mtp => Mode::Mtp,
    };
    Config { mode, k: spec.k, ngram_max: spec.ngram_max, ngram_min: spec.ngram_min, window: spec.window }
}

static PAGED: OnceLock<Mutex<HashMap<usize, bool>>> = OnceLock::new();
static GROUPS: OnceLock<Mutex<HashMap<usize, BatchGroup>>> = OnceLock::new();
static SPARSE_NOTED: AtomicBool = AtomicBool::new(false);

/// Maps the engine crate's error back to the workspace error (Java's checked `Exception` in the loader).
fn engine_error(e: crate::engine::EngineError) -> Error {
    match e {
        crate::engine::EngineError::InvalidArgument(m) => Error::invalid(m),
        crate::engine::EngineError::Io(e) => Error::Io(e),
        crate::engine::EngineError::Base(e) => e,
        crate::engine::EngineError::Overloaded(m) => Error::Io(io::Error::other(m)),
        crate::engine::EngineError::Abandoned => Error::Io(io::Error::other("abandoned")),
    }
}

/// Removes the per-model `backend.kv-paged=auto` decision and its batch group (the model's weights are going away).
pub fn forget_paged(w: &ModelWeights) {
    let key = w as *const ModelWeights as usize;
    if let Some(map) = PAGED.get() {
        map.lock().unwrap_or_else(|e| e.into_inner()).remove(&key);
    }
    if let Some(map) = GROUPS.get() {
        map.lock().unwrap_or_else(|e| e.into_inner()).remove(&key);
    }
}

/// `MetalBackend.planStreams`: with the memory planner on and no explicit hot budget, whether the planner finds
/// streaming cheaper than keeping the KV cache resident (or resident impossible) for `slots * ctx` positions.
#[allow(clippy::too_many_arguments)]
fn plan_streams(
    weights: &ModelWeights,
    ctx: usize,
    slots: usize,
    max_batch: usize,
    kv_dtype: KvDtype,
    opts: &jllm_metal::OpenOptions,
    tier: &KvTierConfig,
) -> bool {
    let Ok(dec) = weights.decoder() else { return false };
    let per_pos = jllm_metal::MetalBackend::kv_bytes_per_position(weights, kv_dtype).min(i64::MAX as u64) as i64;
    if per_pos == 0 || tier.stream == Stream::Off {
        return false;
    }
    let Some(g) = dec.attention().as_gqa() else { return false };
    let ws = jllm_metal::memory::working_set(opts).min(i64::MAX as u64) as i64;
    let layers = dec.core.layers;
    let mut expert_bytes = vec![0i64; layers];
    let mut experts = vec![0i32; layers];
    let mut top_k = vec![0i32; layers];
    let mut expert_total = 0i64;
    for l in 0..layers {
        if let jllm_model::mlp::Mlp::Moe(m) = &dec.layers[l].mlp
            && let jllm_model::weights::MlpWeights::Moe(mw) = &weights.decoder_layer(l).mlp
        {
            let bytes = mw.exp_gate_up.data().len() as i64
                + mw.exp_gate_up.second().map_or(0, |s| s.data().len() as i64)
                + mw.exp_down.data().len() as i64
                + mw.exp_down.second().map_or(0, |s| s.data().len() as i64);
            expert_bytes[l] = bytes / m.experts.max(1) as i64;
            experts[l] = m.experts as i32;
            top_k[l] = m.top_k as i32;
            expert_total += bytes;
        }
    }
    let acts = (i64::from(jllm_metal::constants::ATT_TILE.min(max_batch as i32)) * g.heads as i64 * ctx as i64 * 4)
        + max_batch as i64 * (3 * dec.core.dim as i64 + 2 * g.q_dim() as i64 + 2 * dec.max_mlp_dim() as i64) * 4
        + weights.lm_head.rows() as i64 * 4 * 17
        + (128i64 << 20);
    let fixed = weights.byte_size().min(i64::MAX as u64) as i64 - expert_total
        + slots as i64 * acts
        + jllm_metal::ledger::DeviceLedger::global().total().min(i64::MAX as u64) as i64;
    let row_bytes = kv_dtype.row_bytes(g.kv_dim(), g.kv_heads) as i64;
    let inputs = jllm_metal::planner::Inputs {
        budget: ws,
        fixed,
        expert_bytes,
        experts,
        top_k,
        usage: None,
        kv_per_position: per_pos,
        kv_positions: slots as i64 * ctx as i64,
        can_stream: true,
        window_bytes: slots as i64 * 4 * ctx as i64 * row_bytes,
        layers: layers as i32,
        typical_positions: 1.max(ctx as i64 / 2),
        stage_bytes_per_us: jllm_metal::planner::STAGE_BYTES_PER_US,
    };
    let plan = jllm_metal::planner::plan(&inputs, &jllm_metal::expert_placement::Costs::default());
    for line in jllm_metal::planner::describe(&inputs, &plan) {
        eprintln!("Metal memory plan (load): {line}");
    }
    plan.mode == jllm_metal::planner::Mode::Streamed
}

/// `Metal.OpenOptions` from the settings: `backend.metal.lib` is Java's library path, used as the emulator library
/// path by the Rust `jllm-metal` crate.
pub(crate) fn metal_open_options(s: &Settings) -> Result<jllm_metal::OpenOptions> {
    Ok(jllm_metal::OpenOptions {
        emulator: None,
        lib: s.opt("backend.metal.lib")?.map(PathBuf::from),
    })
}

/// `CpuBackend.anySpecial`: whether some layer has attention sinks, chunked attention or the attention temperature
/// at this context (gpt-oss, Llama 4).
fn any_special(d: &Decoder, ctx: i32) -> bool {
    d.layers.iter().any(|s| match &s.attn {
        Attention::Gqa(g) => g.for_context(ctx.max(0) as usize).special(),
        Attention::Mla(_) => false,
    })
}

fn eos_to_i32(v: &Value) -> Option<i32> {
    match v {
        Value::Long(n) => Some(*n as i32),
        Value::Double(d) => Some(*d as i32),
        Value::Float(f) => Some(*f as i32),
        _ => None,
    }
}

// ------------------------------------------------------------------ the multimodal projector lookup

fn locate_mmproj(s: &Settings, hub: Option<&HuggingFaceHub>, model: &str, model_file: &Path) -> Result<Option<PathBuf>> {
    if !s.get_bool("vision.enabled")? {
        return Ok(None);
    }
    let abs = std::path::absolute(model_file)?;
    let dir = abs.parent().map(Path::to_path_buf);
    let revision = s.get("model.revision")?;
    let local = model.to_lowercase().ends_with(".gguf");
    if let Some(explicit) = s.opt("model.mmproj")? {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Ok(Some(std::path::absolute(&p)?));
        }
        if let Some(d) = &dir {
            let q = d.join(explicit);
            if q.is_file() {
                return Ok(Some(q));
            }
        }
        let dstr = dir.as_ref().map(|d| d.display().to_string()).unwrap_or_default();
        if !local {
            if let Some(h) = hub {
                let target = dir.clone().unwrap_or_else(|| PathBuf::from("."));
                return match h.ensure(model, revision, &target, explicit) {
                    Ok(p) => Ok(Some(p)),
                    Err(e) => Err(Error::Io(io::Error::other(format!(
                        "model.mmproj={explicit}: not a file, not in {dstr} and not downloadable ({e})"
                    )))),
                };
            }
        }
        return Err(Error::Io(io::Error::other(format!(
            "model.mmproj={explicit} is not a file (looked in the working directory and {dstr})"
        ))));
    }
    let mut names: Vec<String> = Vec::new();
    if let Some(d) = &dir {
        if d.is_dir() {
            if let Ok(rd) = std::fs::read_dir(d) {
                for e in rd.flatten() {
                    if e.path().is_file() {
                        if let Some(n) = e.file_name().to_str() {
                            names.push(n.to_string());
                        }
                    }
                }
            }
        }
    }
    let file_name = abs.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if let Some(pick) = choose_mmproj(&names, file_name) {
        return Ok(Some(dir.unwrap_or_default().join(pick)));
    }
    if local || hub.is_none() || !s.get_bool("vision.auto-download")? {
        return Ok(None);
    }
    let Some(h) = hub else { return Ok(None) };
    let Some(listing) = h.cached_listing(model, revision) else { return Ok(None) };
    let remote: Vec<String> = listing.iter().map(|f| f.name.clone()).collect();
    let Some(r) = choose_mmproj(&remote, file_name) else { return Ok(None) };
    eprintln!("vision: downloading the projector {r} of {model}");
    let target = dir.clone().unwrap_or_else(|| PathBuf::from("."));
    match h.ensure(model, revision, &target, &r) {
        Ok(p) => Ok(Some(p)),
        Err(e) => {
            eprintln!("note: cannot look for a vision projector of {model}: {e}");
            Ok(None)
        }
    }
}

fn is_mmproj(name: &str) -> bool {
    let base = name.rsplit('/').next().unwrap_or(name).to_lowercase();
    base.starts_with("mmproj") && base.ends_with(".gguf")
}

fn quant_token(tok: &str) -> bool {
    let low = tok.to_ascii_lowercase();
    let b = low.as_bytes();
    if low == "f16" || low == "f32" || low == "bf16" {
        return true;
    }
    let word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    if b.len() >= 2 && b[0] == b'q' && b[1].is_ascii_digit() && b[2..].iter().all(|&c| word(c)) {
        return true;
    }
    if b.len() >= 3 && b[0] == b'i' && b[1] == b'q' && b[2].is_ascii_digit() && b[3..].iter().all(|&c| word(c)) {
        return true;
    }
    false
}

fn strip_quant_suffix(base: &str) -> &str {
    let bytes = base.as_bytes();
    for (i, &c) in bytes.iter().enumerate() {
        if matches!(c, b'-' | b'_' | b'.') && quant_token(&base[i + 1..]) {
            return &base[..i];
        }
    }
    base
}

fn strip_split_suffix(base: &str) -> &str {
    let b = base.as_bytes();
    let n = b.len();
    if n >= 15 && &b[n - 15..n - 14] == b"-" && &b[n - 9..n - 5] == b"-of-" {
        let d = |s: &[u8]| s.iter().all(u8::is_ascii_digit);
        if d(&b[n - 14..n - 9]) && d(&b[n - 5..]) {
            return &base[..n - 15];
        }
    }
    base
}

fn mmproj_stem(model_file: &str) -> String {
    let mut base = model_file.rsplit('/').next().unwrap_or(model_file);
    if base.to_lowercase().ends_with(".gguf") {
        base = &base[..base.len() - 5];
    }
    base = strip_split_suffix(base);
    loop {
        let prev = base;
        base = strip_quant_suffix(base);
        if base == prev {
            break;
        }
    }
    base.to_lowercase()
}

fn choose_mmproj(names: &[String], model_file: &str) -> Option<String> {
    let mut cand: Vec<&String> = names
        .iter()
        .filter(|n| is_mmproj(n) && !n.ends_with(".incomplete"))
        .collect();
    cand.sort();
    if cand.is_empty() {
        return None;
    }
    let stem = mmproj_stem(model_file);
    let mut best: Option<&String> = None;
    let mut best_score = i32::MIN;
    for n in cand {
        let low = n.to_lowercase();
        let mut score = 0i32;
        if !stem.is_empty() && low.contains(&stem) {
            score += 100;
        }
        if low.contains("f16") && !low.contains("bf16") {
            score += 30;
        } else if low.contains("bf16") {
            score += 20;
        } else if low.contains("q8_0") {
            score += 10;
        } else if low.contains("f32") {
            score += 5;
        }
        if score > best_score || (score == best_score && best.is_none_or(|b| n.as_str() < b.as_str())) {
            best = Some(n);
            best_score = score;
        }
    }
    best.cloned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projector_choice_ranks_names_and_stems() {
        let names: Vec<String> = [
            "README.md",
            "mmproj-F16.gguf",
            "mmproj-SmolVLM-256M-Instruct-f16.gguf",
            "mmproj-SmolVLM-256M-Instruct-bf16.gguf",
            "mmproj-other-q8_0.gguf",
            "mmproj-x.gguf.incomplete",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert_eq!(choose_mmproj(&names, "SmolVLM-256M-Instruct-Q8_0.gguf").as_deref(), Some("mmproj-SmolVLM-256M-Instruct-f16.gguf"));
        assert_eq!(choose_mmproj(&names, "smolvlm-256m-instruct-q4_k_m.gguf").as_deref(), Some("mmproj-SmolVLM-256M-Instruct-f16.gguf"));
        assert_eq!(choose_mmproj(&["mmproj-b.gguf".to_string(), "mmproj-a.gguf".to_string()], "x.gguf").as_deref(), Some("mmproj-a.gguf"));
        assert_eq!(mmproj_stem("/a/SmolVLM-256M-Instruct-Q8_0.gguf"), "smolvlm-256m-instruct");
        assert_eq!(mmproj_stem("M-Q4_K_M-00001-of-00003.gguf"), "m");
        assert_eq!(choose_mmproj(&["mmproj-x.gguf.incomplete".to_string()], "x.gguf"), None);
        assert!(!is_mmproj("model.gguf") && is_mmproj("sub/mmproj-f16.gguf"));
    }

    #[test]
    fn settings_helpers_and_explicit_flags() {
        let s = Settings::load_from(
            jllm_base::settings::BUNDLED,
            &["run", "--backend", "cpu"],
            None,
            Path::new("/nonexistent/jllm.properties"),
        )
        .unwrap();
        assert!(!ModelLoader::explicit_ctx(&s).unwrap());
        assert!(!ModelLoader::explicit_batch(&s).unwrap());
        assert_eq!(ModelLoader::resolve_backend(&s).unwrap(), "cpu");
        assert!(ModelLoader::int8_activations("auto").unwrap());
        assert!(!ModelLoader::int8_activations("FALSE").unwrap());
        assert_eq!(
            ModelLoader::int8_activations("maybe").unwrap_err().to_string(),
            "backend.cpu.int8-activations must be auto, true or false, got 'maybe'"
        );
        assert!(ModelLoader::tier_config(&s).unwrap().is_none());
        assert!(!ModelLoader::mixed_wanted(&s, &jllm_model::Architecture::parse_text(include_str!("../../../fixtures/model/arch/hub-qwen3-0.6b.json")).unwrap()).unwrap());
        let s2 = s.with(&[("backend.ctx", "2048")]).unwrap();
        assert!(ModelLoader::explicit_ctx(&s2).unwrap());
        assert_eq!(s2.get_int("backend.ctx").unwrap(), 2048);
        let s3 = s.with(&[("backend.batch", "32")]).unwrap();
        assert!(ModelLoader::explicit_batch(&s3).unwrap());
    }
}
