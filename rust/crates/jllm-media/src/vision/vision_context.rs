//! Port of `vision/VisionContext.java`: a loaded multimodal projector bound to a text model: encodes pictures into
//! embeddings and builds the [`MediaPrompt`] the engine runs (docs/20, `rust/docs/24-vision.md`).
//!
//! It knows how each model family frames a picture in the prompt (SmolVLM's tiles with `<row_1_col_2>` markers and a
//! global overview, Gemma 3's `<start_of_image> ... <end_of_image>`, Qwen-VL's `<|vision_start|> ... <|vision_end|>`)
//! and, for Qwen-VL, the three-axis rotary positions of the picture tokens. Encoded pictures are kept in an LRU
//! bounded by `vision.cache-mb`.
//!
//! Java is `synchronized` on `build`: here a `Mutex` around the cache and the last-encode counters serializes builds
//! the same way. The encoder is chosen as `VisionEncoders.create` does: `metal` forces the GPU and fails when it is
//! unavailable, `auto` takes the GPU when it can and falls back to the CPU (printing a note on a failure), and any
//! other value uses the CPU.
#![forbid(unsafe_code)]

use super::clip_cpu::ClipCpu;
use super::clip_metal::{self, ClipMetal};
use super::clip_model::ClipModel;
use super::mmproj;
use super::preprocess::{self, Limits, Pixels, Prepared, Projector};
use super::rgb::Rgb;
use super::vision_encoder::{Encoded as EncodedImage, VisionEncoder};
use jllm_base::{Error, Result};
use jllm_engine::engine::{EngineError, MediaPrompt, MediaVision, Span, VisionImage};
use jllm_model::arch::Architecture;
use jllm_model::rope::RopePositions;
use jllm_tokenizer::{Tokenizer, IMAGE_MARK};
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

fn io_err(msg: impl Into<String>) -> Error {
    Error::Io(std::io::Error::other(msg.into()))
}

fn engine_err(e: EngineError) -> Error {
    match e {
        EngineError::InvalidArgument(m) => Error::invalid(m),
        EngineError::Base(e) => e,
        EngineError::Io(e) => Error::Io(e),
        EngineError::Overloaded(m) => io_err(m),
        EngineError::Abandoned => io_err("abandoned"),
    }
}

/// Options of [`VisionContext::open`].
#[derive(Clone, Debug)]
pub struct Options {
    /// `cpu`, `metal` or `auto`.
    pub backend: String,
    /// CPU threads (0 = all cores).
    pub threads: usize,
    /// Image token budget overrides.
    pub limits: Limits,
    /// Megabytes of encoded pictures to keep.
    pub cache_mb: usize,
    /// Explicit path of `libjllm_metal` (`VisionContext.Options.metalLib`).
    pub metal_lib: Option<String>,
}

impl Options {
    pub fn defaults() -> Options {
        Options { backend: "cpu".to_string(), threads: 0, limits: Limits::NONE, cache_mb: 256, metal_lib: None }
    }

    pub fn new(backend: impl Into<String>, threads: usize, limits: Limits, cache_mb: usize) -> Options {
        Options { backend: backend.into(), threads, limits, cache_mb, metal_lib: None }
    }
}

impl Default for Options {
    fn default() -> Self {
        Options::defaults()
    }
}

#[derive(Clone)]
struct Chunk {
    embd: Vec<f32>,
    tokens: usize,
    nx: i32,
    ny: i32,
    hash: String,
    deepstack: Option<Vec<Vec<f32>>>,
}

#[derive(Clone)]
enum Part {
    Ids(Vec<i32>),
    Chunk(Chunk),
}

#[derive(Clone)]
struct Encoded {
    parts: Vec<Part>,
    bytes: u64,
}

#[derive(Default)]
struct State {
    /// LRU order: least recently used at the front, most recently used at the back.
    cache: VecDeque<(String, Arc<Encoded>)>,
    cache_bytes: u64,
    last_encode_ms: f64,
    last_images: usize,
}

impl State {
    fn get(&mut self, key: &str) -> Option<Arc<Encoded>> {
        let pos = self.cache.iter().position(|(k, _)| k == key)?;
        let entry = self.cache.remove(pos)?;
        let arc = entry.1.clone();
        self.cache.push_back(entry);
        Some(arc)
    }
}

/// A loaded multimodal projector bound to a text model.
pub struct VisionContext {
    clip: Arc<ClipModel>,
    encoder: Box<dyn VisionEncoder>,
    tok: Arc<Tokenizer>,
    text_dim: usize,
    opts: Options,
    placeholder: i32,
    mrope: Vec<i32>,
    mrope_interleaved: bool,
    fingerprint: String,
    state: Mutex<State>,
}

impl VisionContext {
    /// Opens a projector file for a text model. Errors if the file is not a usable vision projector, or it does not
    /// fit the text model (`IOException` in Java; the same messages).
    pub fn open(mmproj: &Path, tok: Arc<Tokenizer>, arch: &Architecture, opts: Options) -> Result<VisionContext> {
        let clip = Arc::new(ClipModel::open(mmproj)?);
        let encoder = create_encoder(clip.clone(), &opts)?;
        match VisionContext::new(clip, encoder, tok, arch, opts) {
            Ok(v) => Ok(v),
            Err(Error::InvalidArgument(m)) => Err(io_err(m)),
            Err(e) => Err(e),
        }
    }

    fn new(clip: Arc<ClipModel>, encoder: Box<dyn VisionEncoder>, tok: Arc<Tokenizer>, arch: &Architecture, opts: Options) -> Result<VisionContext> {
        let text_dim = arch.core().dim;
        let table = match arch {
            Architecture::Decoder(d) => d.rope_tables.first(),
            Architecture::Qwen3Next(q) => Some(&q.rope),
            _ => None,
        };
        let (mrope, mrope_interleaved) = match table {
            Some(t) => (t.mrope.clone(), t.mrope_interleaved),
            None => (Vec::new(), false),
        };
        let qwen = matches!(clip.projector, Projector::Qwen2vl | Projector::Qwen25vl | Projector::Qwen3vl);
        if qwen && mrope.is_empty() {
            return Err(Error::invalid(format!(
                "the text model has no multimodal rotary sections (rope.dimension_sections), which {} needs: it is not a Qwen-VL model",
                clip.projector.id()
            )));
        }
        let pad_name = match clip.projector {
            Projector::Idefics3 => "<image>",
            Projector::Gemma3 => "<image_soft_token>",
            _ => "<|image_pad|>",
        };
        let mut id = tok.token_id(pad_name);
        if id < 0 && clip.projector == Projector::Gemma3 {
            // the text-only vocabulary of a Gemma 3 GGUF stops before <image_soft_token> (id 262144); the placeholder is
            // never looked up (the picture's rows are given), so any id will do: <pad>, as llama.cpp's batch has none
            id = tok.token_id("<pad>");
            if id < 0 {
                id = 0;
            }
        }
        if id < 0 {
            return Err(Error::invalid(format!(
                "the text model's vocabulary has no {pad_name} token, which {} pictures use as their placeholder",
                clip.projector.id()
            )));
        }
        let filename = clip.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let fingerprint = format!(
            "{filename}:{}:{}:{}",
            clip.byte_size(),
            opts.limits.min_tokens,
            opts.limits.max_tokens
        );
        // fail early on the usual mistake: a projector made for another text model
        if clip.projection_dim as usize != text_dim {
            return Err(Error::invalid(format!(
                "the projector {filename} produces {}-wide embeddings, the text model is {text_dim} wide: it is the wrong mmproj file for this model",
                clip.projection_dim
            )));
        }
        Ok(VisionContext {
            clip,
            encoder,
            tok,
            text_dim,
            opts,
            placeholder: id,
            mrope,
            mrope_interleaved,
            fingerprint,
            state: Mutex::new(State::default()),
        })
    }

    pub fn clip(&self) -> &Arc<ClipModel> {
        &self.clip
    }

    pub fn projector(&self) -> Projector {
        self.clip.projector
    }

    pub fn file(&self) -> &Path {
        &self.clip.path
    }

    pub fn encoder_name(&self) -> String {
        self.encoder.name()
    }

    /// One line for logs and the console.
    pub fn describe(&self) -> String {
        let filename = self.clip.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        format!(
            "{} ({}, {} layers x {}, {})",
            self.clip.projector.id(),
            filename,
            self.clip.n_layer,
            self.clip.n_embd,
            self.encoder.name()
        )
    }

    /// Milliseconds the last [`build`](Self::build) spent encoding new pictures (0 when all came from the cache).
    pub fn last_encode_ms(&self) -> f64 {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).last_encode_ms
    }

    /// How many pictures the last [`build`](Self::build) had to encode (the others were cached).
    pub fn last_encoded_images(&self) -> usize {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).last_images
    }

    pub fn text_dim(&self) -> usize {
        self.text_dim
    }

    // ------------------------------------------------------------------ building prompts

    /// Replaces each [`jllm_tokenizer::IMAGE_MARK`] of `ids` by the tokens of the next picture and returns the prompt
    /// for the engine.
    pub fn build(&self, ids: &[i32], images: &[Rgb]) -> Result<MediaPrompt> {
        let marks = ids.iter().filter(|&&id| id == IMAGE_MARK).count();
        if marks != images.len() {
            return Err(Error::invalid(format!(
                "the prompt has {marks} image placeholders and {} images",
                images.len()
            )));
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.last_encode_ms = 0.0;
        st.last_images = 0;
        let mut out: Vec<i32> = Vec::with_capacity(ids.len() + 16);
        let mut spans: Vec<Span> = Vec::new();
        let mut grids: Vec<(i32, i32)> = Vec::new();
        let mut k = 0;
        for &id in ids {
            if id != IMAGE_MARK {
                out.push(id);
                continue;
            }
            let enc = self.encode_locked(&mut st, &images[k])?;
            k += 1;
            for p in &enc.parts {
                match p {
                    Part::Ids(v) => out.extend_from_slice(v),
                    Part::Chunk(c) => {
                        let start = out.len();
                        out.extend(std::iter::repeat_n(self.placeholder, c.tokens));
                        spans.push(Span {
                            start,
                            length: c.tokens,
                            hash: c.hash.clone(),
                            embeds: c.embd.clone(),
                            deepstack: c.deepstack.clone(),
                        });
                        grids.push((c.nx, c.ny));
                    }
                }
            }
        }
        let rope = if self.mrope.is_empty() {
            None
        } else {
            Some(self.rope_positions(out.len(), &spans, &grids)?)
        };
        let causal = std::env::var("JLLM_VISION_CAUSAL").map(|v| v == "true").unwrap_or(false);
        let non_causal = self.clip.projector == Projector::Gemma3 && !causal;
        MediaPrompt::new(out, spans, rope, non_causal).map_err(engine_err)
    }

    /// M-RoPE: text counts up; a picture takes `(t, row, column)` from its start and advances by its larger side.
    fn rope_positions(&self, n: usize, spans: &[Span], grids: &[(i32, i32)]) -> Result<RopePositions> {
        let mut t = vec![0i32; n];
        let mut h = vec![0i32; n];
        let mut w = vec![0i32; n];
        let mut e = if self.mrope_interleaved { Some(vec![0i32; n]) } else { None };
        let mut next = 0i32;
        let mut si = 0usize;
        let mut i = 0usize;
        while i < n {
            if si < spans.len() && spans[si].start == i {
                let s = &spans[si];
                let nx = grids[si].0.max(1);
                let ny = grids[si].1.max(1);
                for j in 0..s.length {
                    t[i + j] = next;
                    h[i + j] = next + (j as i32) / nx;
                    w[i + j] = next + (j as i32) % nx;
                }
                // (e stays 0 inside a picture)
                next += nx.max(ny);
                i += s.length;
                si += 1;
            } else {
                t[i] = next;
                h[i] = next;
                w[i] = next;
                if let Some(ev) = e.as_mut() {
                    ev[i] = next;
                }
                next += 1;
                i += 1;
            }
        }
        if self.mrope.len() != 3 {
            return Err(Error::invalid("inconsistent rope positions"));
        }
        let sec = [self.mrope[0], self.mrope[1], self.mrope[2]];
        let tail_shift = n as i32 - next;
        let rp = RopePositions::new(t, h, w, e, sec, self.mrope_interleaved, tail_shift)?;
        Ok(rp)
    }

    // ------------------------------------------------------------------ encoding

    fn encode_locked(&self, st: &mut State, img: &Rgb) -> Result<Arc<Encoded>> {
        let key = digest(&format!("{}|{}", img.hash(), self.fingerprint));
        if let Some(hit) = st.get(&key) {
            return Ok(hit);
        }
        let t0 = Instant::now();
        let pp = preprocess::preprocess(&self.clip.vision_params(), img, self.opts.limits)?;
        let parts = match self.clip.projector {
            Projector::Idefics3 => self.idefics3_parts(&pp, &key)?,
            Projector::Gemma3 => self.framed("<start_of_image>", "<end_of_image>", &pp, &key)?,
            _ => self.framed("<|vision_start|>", "<|vision_end|>", &pp, &key)?,
        };
        let mut bytes = 0u64;
        for p in &parts {
            if let Part::Chunk(c) = p {
                bytes += 4 * c.embd.len() as u64;
                if let Some(ds) = &c.deepstack {
                    for d in ds {
                        bytes += 4 * d.len() as u64;
                    }
                }
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        st.last_encode_ms += ms;
        st.last_images += 1;
        let enc = Arc::new(Encoded { parts, bytes });
        st.cache.push_back((key.clone(), enc.clone()));
        st.cache_bytes += bytes;
        let limit = (self.opts.cache_mb as u64) << 20;
        while st.cache_bytes > limit && st.cache.len() > 1 {
            if st.cache.front().is_some_and(|(k, _)| k == &key) {
                break;
            }
            if let Some((_, old)) = st.cache.pop_front() {
                st.cache_bytes = st.cache_bytes.saturating_sub(old.bytes);
            }
        }
        Ok(enc)
    }

    fn chunk(&self, px: &Pixels, hash: &str, index: usize) -> Result<Chunk> {
        let e: EncodedImage = self.encoder.encode(px)?;
        Ok(Chunk {
            embd: e.embd,
            tokens: e.tokens,
            nx: e.nx,
            ny: e.ny,
            hash: format!("{hash}#{index}"),
            deepstack: e.deepstack,
        })
    }

    fn framed(&self, begin: &str, end: &str, pp: &Prepared, hash: &str) -> Result<Vec<Part>> {
        let px = pp.tiles.first().ok_or_else(|| Error::invalid("preprocessing produced no image tiles"))?;
        Ok(vec![Part::Ids(self.special(begin)?), Part::Chunk(self.chunk(px, hash, 0)?), Part::Ids(self.special(end)?)])
    }

    /// SmolVLM / Idefics3: each tile is introduced by `<fake_token_around_image><row_R_col_C>`, rows are separated by a
    /// newline, then `\n\n<fake_token_around_image><global-img>`, the overview and a closing
    /// `<fake_token_around_image>`.
    fn idefics3_parts(&self, pp: &Prepared, hash: &str) -> Result<Vec<Part>> {
        let mut parts = Vec::new();
        let fake = self.special("<fake_token_around_image>")?;
        let mut idx = 0usize;
        let gx = pp.grid_x;
        let gy = pp.grid_y;
        if gx <= 0 || gy <= 0 {
            return Err(Error::invalid("idefics3 preprocessing needs a tile grid"));
        }
        for y in 0..gy {
            for x in 0..gx {
                let n = y * gx + x;
                let tile = pp.tiles.get(n as usize).ok_or_else(|| Error::invalid("idefics3 preprocessing produced too few tiles"))?;
                parts.push(Part::Ids(self.special(&format!("<fake_token_around_image><row_{}_col_{}>", y + 1, x + 1))?));
                parts.push(Part::Chunk(self.chunk(tile, hash, idx)?));
                idx += 1;
            }
            if y != gy - 1 {
                parts.push(Part::Ids(self.single("\n")?));
            }
        }
        let nn = self.single("\n\n")?;
        let glob = self.special("<global-img>")?;
        let mut head = Vec::with_capacity(nn.len() + fake.len() + glob.len());
        head.extend_from_slice(&nn);
        head.extend_from_slice(&fake);
        head.extend_from_slice(&glob);
        parts.push(Part::Ids(head));
        let overview = pp.overview.as_ref().ok_or_else(|| Error::invalid("idefics3 preprocessing produced no overview"))?;
        parts.push(Part::Chunk(self.chunk(overview, hash, idx)?));
        parts.push(Part::Ids(fake));
        Ok(parts)
    }

    fn special(&self, text: &str) -> Result<Vec<i32>> {
        let ids = self.tok.encode_with(text, true);
        if ids.is_empty() {
            return Err(Error::invalid(format!("the vocabulary cannot tokenize {text}")));
        }
        Ok(ids)
    }

    fn single(&self, text: &str) -> Result<Vec<i32>> {
        let ids = self.tok.encode_with(text, true);
        if ids.len() != 1 {
            return Err(Error::invalid(format!(
                "expected {} to be one token, got {}",
                text.replace('\n', "\\n"),
                ids.len()
            )));
        }
        Ok(ids)
    }

    /// Drops the encoded-picture cache (Java `close`: the encoder and the clip model are freed by `Drop`).
    pub fn close(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.cache.clear();
        st.cache_bytes = 0;
    }
}

/// `VisionEncoders.create`: `metal` runs the encoder on the GPU and fails if there is none; `auto` takes the GPU
/// when it can and falls back to the CPU (also when creating the GPU encoder fails, printing Java's note); `cpu` (or
/// anything else) never uses the GPU.
fn create_encoder(clip: Arc<ClipModel>, opts: &Options) -> Result<Box<dyn VisionEncoder>> {
    let b = if opts.backend.is_empty() { "cpu" } else { opts.backend.as_str() };
    if b == "metal" || b == "auto" {
        let metal_opts = clip_metal::open_options(opts.metal_lib.as_deref());
        let no_metal = std::env::var("JLLM_VISION_NO_METAL").map(|v| v == "true").unwrap_or(false);
        let gpu = ClipMetal::available(&metal_opts);
        if gpu && !no_metal {
            match ClipMetal::new(clip.clone(), &metal_opts) {
                Ok(enc) => return Ok(Box::new(enc)),
                Err(e) if b == "metal" => {
                    return Err(match e {
                        Error::InvalidArgument(m) => io_err(m),
                        other => other,
                    });
                }
                Err(e) => eprintln!("note: the vision encoder cannot use the GPU ({e}), using the CPU"),
            }
        } else if b == "metal" {
            return Err(io_err("vision.backend=metal, but the Metal library is not available"));
        }
    }
    let threads = if opts.threads > 0 {
        opts.threads
    } else {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    };
    match ClipCpu::new(clip, threads) {
        Ok(cpu) => Ok(Box::new(cpu)),
        Err(Error::InvalidArgument(m)) => Err(io_err(m)),
        Err(e) => Err(e),
    }
}

impl MediaVision for VisionContext {
    fn build(&self, ids: &[i32], images: &[VisionImage<'_>]) -> std::result::Result<MediaPrompt, EngineError> {
        let mut rgb = Vec::with_capacity(images.len());
        for i in images {
            let data = i.data.to_vec();
            let r = Rgb::new(i.width, i.height, data).map_err(EngineError::from)?;
            rgb.push(r);
        }
        VisionContext::build(self, ids, &rgb).map_err(EngineError::from)
    }

    fn close(&self) {
        VisionContext::close(self);
    }

    fn last_encode_ms(&self) -> f64 {
        VisionContext::last_encode_ms(self)
    }

    fn last_encoded_images(&self) -> usize {
        VisionContext::last_encoded_images(self)
    }
}

/// The [`VisionOpener`](jllm_engine::loader::VisionOpener) registered with the loader: opens a [`VisionContext`] for a
/// GGUF model's projector with the `vision.*` / `backend.*` settings. `jllm-media` depends on `jllm-engine`, not the
/// other way round, so the loader asks through this hook; [`install_loader`] registers it (the CLI calls it at
/// startup) and the console/loader tests can call it too.
struct ContextOpener;

impl jllm_engine::loader::VisionOpener for ContextOpener {
    fn open(
        &self,
        mmproj: &Path,
        tok: Arc<Tokenizer>,
        arch: &Architecture,
        opts: &jllm_engine::loader::VisionOptions,
    ) -> Result<jllm_engine::loader::OpenedVision> {
        let mut o = Options::new(
            opts.backend.clone(),
            usize::try_from(opts.threads.max(0)).unwrap_or(0),
            Limits { min_tokens: opts.image_min_tokens, max_tokens: opts.image_max_tokens },
            usize::try_from(opts.cache_mb.max(0)).unwrap_or(0),
        );
        o.metal_lib = opts.metal_lib.clone();
        let vc = Arc::new(VisionContext::open(mmproj, tok, arch, o)?);
        let description = vc.describe();
        Ok(jllm_engine::loader::OpenedVision {
            vision: vc as Arc<dyn MediaVision>,
            description,
        })
    }
}

/// Registers the real vision projector opener with `jllm_engine::loader::{ModelLoader}`. Idempotent; call it once at
/// process startup (the `jllm` binary does) or before loading a model with `vision.enabled=true`.
pub fn install_loader() {
    jllm_engine::loader::set_vision_opener(Arc::new(ContextOpener));
}

fn digest(s: &str) -> String {
    let h = Sha256::digest(s.as_bytes());
    h.iter().map(|b| format!("{b:02x}")).collect()
}

/// Finds the projector file of a GGUF model (re-export of [`super::mmproj::locate`] for callers of this module).
pub fn locate(s: &jllm_base::Settings, hub: Option<&jllm_model::hub::HuggingFaceHub>, model: &str, model_file: &Path) -> Result<Option<PathBuf>> {
    mmproj::locate(s, hub, model, model_file)
}
