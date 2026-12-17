//! Port of `engine/Engine.java`: the generation loop of one slot. Tokenizes nothing itself (prompts arrive as ids), prefills
//! in chunks, samples one token at a time, streams text, handles stop strings across partial UTF-8, logprobs, `n > 1`
//! choices, prompt-cache reuse, jump-forward under constraints, cancellation, and saves / loads the cache in the
//! background. Docs: docs/10 §10.1-10.4, docs/17 §17.2-17.3, `rust/docs/14-engine.md`.
//!
//! # Shape in Rust
//!
//! * One [`Engine`] owns one [`Backend`] (a `Model` + its `SlotState`) behind a `parking_lot::FairMutex` (Java: a fair
//!   `ReentrantLock` with `tryLock(timeout)`): requests are served one at a time in arrival order, and one that waited longer
//!   than the queue timeout gets [`EngineError::Overloaded`]. Everything that reads or writes the slot (`Core`) is under it.
//! * What other threads may look at without the lock (`cached_prefix`, `cached_length`, `busy`) is a small snapshot
//!   ([`View`]) that `Core` updates exactly where Java writes its `volatile` fields.
//! * Cancellation is a `&dyn Fn() -> bool` (a closure over the server's `CancelFlag`, an `Arc<AtomicBool>`, ...).
//! * Sinks are [`ChoiceSink`] methods returning `io::Result<()>`: a failed write (client gone) ends the request with that
//!   error and leaves the cache marked invalid, like a Java exception thrown by the sink.
//! * Token ids are `i32` here (the sampler, tokenizer and KV tree use `i32`) and `u32` toward the `Model` (docs/30 §30.4).
//! * Speculation ([`Speculation`]) and the batch group's pause protocol ([`PauseControl`]) are traits E5 / E3 implement.
//! * The prompt cache of `renderChat` is passed in by the caller (`PromptCache` borrows its tokenizer, so an engine that
//!   owns an `Arc<Tokenizer>` cannot own one without `unsafe`).
#![forbid(unsafe_code)]

use super::batch_group::SlotBackend;
use super::cache_file::{self, Header};
use super::clock::{Clock, SystemClock};
use super::error::{EngineError, Result};
use super::logprob::TokenLogprob;
use super::media::{MediaPrompt, MediaVision};
use super::pause::PauseControl;
use super::priority::{self, Priority};
use super::speculation::Speculation;
use crate::sampling::{Sampler, SamplingParams, TokenConstraint};
use jllm_kv::{KvPool, PoolGuard};
use jllm_model::backend::{Model, StateReader, StateSnapshot};
use jllm_model::Core as ModelCore;
use jllm_tokenizer::chat_template::{ChatTemplate, Format, Message};
use jllm_tokenizer::{PromptCache, StreamDecoder, Tokenizer};
use parking_lot::{Condvar, FairMutex, FairMutexGuard, Mutex};
use std::collections::BTreeSet;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Why a generation ended (the OpenAI `finish_reason`; `Cancelled` is not sent to clients).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::Cancelled => "cancelled",
        }
    }
}

/// `Engine.Stats`. `drafted_tokens` / `accepted_tokens`: speculative tokens of this request; `forced_tokens`: tokens a
/// constraint forced and jump-forward appended without sampling (included in `generated_tokens`).
#[derive(Clone, Debug, PartialEq)]
pub struct Stats {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub drafted_tokens: usize,
    pub accepted_tokens: usize,
    pub forced_tokens: usize,
}

impl Stats {
    pub fn tok_per_sec(&self) -> f64 {
        if self.decode_ms > 0.0 { self.generated_tokens as f64 / (self.decode_ms / 1000.0) } else { 0.0 }
    }
}

/// `Engine.Result`. `logprobs`: one entry per generated token when asked for; `prompt_logprobs`: one entry per prompt token
/// (the first is `None`: nothing predicts it) when asked for.
#[derive(Clone, Debug)]
pub struct Completion {
    pub text: String,
    pub tokens: Vec<i32>,
    pub finish_reason: FinishReason,
    pub stats: Stats,
    pub logprobs: Option<Vec<TokenLogprob>>,
    pub prompt_logprobs: Option<Vec<Option<TokenLogprob>>>,
}

impl Completion {
    /// The sum of the generated tokens' log-probabilities; needs logprobs.
    pub fn cumulative_logprob(&self) -> f64 {
        self.logprobs.as_ref().map_or(0.0, |l| l.iter().map(|x| f64::from(x.logprob)).sum())
    }
}

/// Creates a fresh constraint for each sequence.
pub type ConstraintFactory = Arc<dyn Fn() -> Box<dyn TokenConstraint> + Send + Sync>;

/// `Engine.Decoding`: per-request options beyond `SamplingParams` (OpenAI `logit_bias`, `logprobs`, `echo`,
/// `response_format`). `priority` also orders the request's waits for the device (see `priority`).
#[derive(Clone, Default)]
pub struct Decoding {
    /// Added to the logits before sampling, by token id (length at least the vocabulary).
    pub logit_bias: Option<Vec<f32>>,
    pub logprobs: bool,
    /// Alternatives per position (0 = none).
    pub top_logprobs: usize,
    /// Report the prompt tokens' log-probabilities too: the whole prompt goes through `forward_all` (no prefix cache).
    pub prompt_logprobs: bool,
    pub constraint: Option<ConstraintFactory>,
    pub priority: Priority,
}

impl Decoding {
    /// `Decoding.NONE`.
    pub fn none() -> Decoding {
        Decoding::default()
    }

    pub fn with_priority(&self, p: Priority) -> Decoding {
        Decoding { priority: p, ..self.clone() }
    }

    pub fn with_constraint(&self, c: Option<ConstraintFactory>) -> Decoding {
        Decoding { constraint: c, ..self.clone() }
    }

    /// Whether every step needs its own logits on the CPU (no speculation, no jump-forward, no pipelined greedy decoding).
    fn exact(&self) -> bool {
        self.logprobs || self.prompt_logprobs
    }
}

/// Receives the output of [`Engine::generate_choices`], choice by choice.
pub trait ChoiceSink {
    /// Choice `index` starts (the choices run one after the other).
    fn start(&mut self, _index: usize) -> io::Result<()> {
        Ok(())
    }
    /// The prompt of choice `index` has been prefilled; `prompt_logprobs` is `Some` only with `Decoding::prompt_logprobs`
    /// and then only for choice 0.
    fn prefilled(&mut self, _index: usize, _prompt_logprobs: Option<&[Option<TokenLogprob>]>) -> io::Result<()> {
        Ok(())
    }
    /// Text of choice `index`, as it becomes available.
    fn text(&mut self, index: usize, text: &str) -> io::Result<()>;
    /// A generated token's log-probability (with `Decoding::logprobs`), before the text it adds.
    fn token(&mut self, _index: usize, _lp: &TokenLogprob) -> io::Result<()> {
        Ok(())
    }
    /// Choice `index` is finished.
    fn done(&mut self, _index: usize, _r: &Completion) -> io::Result<()> {
        Ok(())
    }
}

struct NullSink;
impl ChoiceSink for NullSink {
    fn text(&mut self, _: usize, _: &str) -> io::Result<()> {
        Ok(())
    }
}

/// A closure as a text-only sink (`Engine.TextSink`).
pub struct TextSink<'a>(pub &'a mut dyn FnMut(&str) -> io::Result<()>);
impl ChoiceSink for TextSink<'_> {
    fn text(&mut self, _: usize, t: &str) -> io::Result<()> {
        (self.0)(t)
    }
}

/// What other threads may read without the engine lock: the cached tokens and how many of them are valid (0 while a
/// request runs: the cache is being overwritten).
struct View {
    len: AtomicUsize,
    tokens: Mutex<Arc<Vec<i32>>>,
}

/// Everything under the engine lock.
struct Core {
    backend: SlotBackend,
    /// Tokens whose rows the KV cache holds (valid up to `cached_len`).
    cached: Arc<Vec<i32>>,
    cached_len: usize,
    /// Whether the backend's rotary rows hold Qwen-VL positions (an earlier request had pictures).
    rope_dirty: bool,
    spec: Option<Box<dyn Speculation>>,
    view: Arc<View>,
}

impl Core {
    fn set_len(&mut self, n: usize) {
        self.cached_len = n;
        self.view.len.store(n, Ordering::Release);
    }

    fn set_cache(&mut self, tokens: Vec<i32>, len: usize) {
        self.cached = Arc::new(tokens);
        self.cached_len = len;
        *self.view.tokens.lock() = self.cached.clone();
        self.view.len.store(len, Ordering::Release);
    }

    fn has_kv_sequence(&self) -> bool {
        self.backend.is_paged()
    }

    fn checkpoint(&mut self, tokens: &dyn Fn() -> Vec<u32>, n: usize, cancelled: &dyn Fn() -> bool) -> Result<usize> {
        Ok(self.backend.checkpoint(tokens, n, cancelled)?)
    }
}

/// The lock held; records the time of the release (Java's overridden `unlock()`: `lastActive`).
struct Held<'a> {
    g: FairMutexGuard<'a, Core>,
    last: &'a AtomicI64,
    clock: &'a dyn Clock,
}

impl std::ops::Deref for Held<'_> {
    type Target = Core;
    fn deref(&self) -> &Core {
        &self.g
    }
}
impl std::ops::DerefMut for Held<'_> {
    fn deref_mut(&mut self) -> &mut Core {
        &mut self.g
    }
}
impl Drop for Held<'_> {
    fn drop(&mut self) {
        self.last.store(self.clock.nanos(), Ordering::Release);
    }
}

/// The save machinery shared with [`PendingSave`]s: one save at a time per engine, and the pin `[0, saving_up_to)`.
struct SaveShared {
    busy: Mutex<bool>,
    busy_cv: Condvar,
    saving_up_to: Mutex<usize>,
    pin_cv: Condvar,
}

impl SaveShared {
    fn release(&self) {
        *self.busy.lock() = false;
        self.busy_cv.notify_all();
    }
}

enum Source {
    /// A paged cache's frozen blocks (nothing is pinned: later requests copy a block before writing it).
    Snapshot(Box<dyn StateSnapshot>),
    /// A flat cache's rows `[0, n)`, read while later requests write positions `>= n` (pinned).
    Reader(Arc<dyn StateReader>),
}

/// A save whose tokens are fixed and whose rows are still to be written ([`write`](Self::write)). Until then positions
/// `[0, tokens().len())` of a flat cache are pinned: requests that only write later positions run meanwhile; one that would
/// rewrite a pinned row, a load and a prefix copy into this engine wait. Dropping it without writing releases the pin.
pub struct PendingSave {
    file: PathBuf,
    header: Header,
    source: Option<Source>,
    shared: Arc<SaveShared>,
}

impl PendingSave {
    pub fn tokens(&self) -> &[i32] {
        &self.header.tokens
    }

    pub fn file(&self) -> &Path {
        &self.file
    }

    /// Writes the rows (on any thread, without holding the engine) and releases the pin, also when writing fails.
    pub fn write(mut self) -> Result<usize> {
        let n = self.header.tokens.len();
        let Some(source) = self.source.take() else { return Ok(n) }; // written under the lock already
        let r = match &source {
            Source::Snapshot(s) => cache_file::write(&self.file, &self.header, |w| s.write(w)),
            Source::Reader(rd) => cache_file::write(&self.file, &self.header, |w| rd.write(n, w)),
        };
        drop(source); // closes a snapshot (releases its blocks)
        self.finish();
        r?;
        Ok(n)
    }

    fn finish(&mut self) {
        *self.shared.saving_up_to.lock() = 0;
        self.shared.pin_cv.notify_all();
        self.shared.release();
    }
}

impl Drop for PendingSave {
    fn drop(&mut self) {
        if self.source.is_some() {
            self.source = None;
            self.finish();
        }
    }
}

/// Configures an [`Engine`] (Java: the constructor overloads).
pub struct EngineBuilder {
    backend: SlotBackend,
    tokenizer: Arc<Tokenizer>,
    vocab_size: usize,
    model_type: String,
    config_eos: Vec<i32>,
    eos_ids: Vec<i32>,
    queue_timeout_ms: u64,
    template: Option<Format>,
    clock: Arc<dyn Clock>,
}

impl EngineBuilder {
    /// How long a request may wait for the engine while another runs before [`EngineError::Overloaded`]; 0 = indefinitely.
    pub fn queue_timeout_ms(mut self, ms: u64) -> Self {
        self.queue_timeout_ms = ms;
        self
    }

    /// The chat format of the model family (default: `ChatTemplate::for_model_type_with(model_type, tokenizer)`).
    pub fn template(mut self, t: Format) -> Self {
        self.template = Some(t);
        self
    }

    pub fn clock(mut self, c: Arc<dyn Clock>) -> Self {
        self.clock = c;
        self
    }

    pub fn build(self) -> Result<Engine> {
        let template = match self.template {
            Some(t) => t,
            None => ChatTemplate::for_model_type_with(&self.model_type, Some(&self.tokenizer))?,
        };
        let mut stops: BTreeSet<i32> = self.eos_ids.iter().copied().collect();
        stops.extend(template.stop_ids(&self.tokenizer));
        if stops.is_empty() {
            eprintln!(
                "note: no end-of-sequence token id is known for this model (config.json, generation_config.json, tokenizer and chat template have none): generation ends only at max_tokens or a stop string"
            );
        }
        // the token an empty prompt is replaced with: the tokenizer's EOS, else config.json's first eos_token_id, else the
        // smallest known stop id (the choice must not vary between runs)
        let mut empty = self.tokenizer.eos_id();
        if empty < 0 && !self.config_eos.is_empty() {
            empty = self.config_eos[0];
        }
        if empty < 0 {
            empty = stops.iter().next().copied().unwrap_or(-1);
        }
        let model = self.backend.model().clone();
        let pool = self.backend.paged_pool();
        let paged = self.backend.is_paged();
        let pause = self.backend.pause_control();
        let view = Arc::new(View { len: AtomicUsize::new(0), tokens: Mutex::new(Arc::new(Vec::new())) });
        let now = self.clock.nanos();
        Ok(Engine {
            model,
            tokenizer: self.tokenizer,
            vocab_size: self.vocab_size,
            eos_ids: stops,
            template,
            queue_timeout_ms: self.queue_timeout_ms,
            empty_prompt_token: empty,
            paged,
            pool,
            clock: self.clock,
            last_active: AtomicI64::new(now),
            view: view.clone(),
            jump_forward: AtomicBool::new(true),
            closed: AtomicBool::new(false),
            saves: Arc::new(SaveShared {
                busy: Mutex::new(false),
                busy_cv: Condvar::new(),
                saving_up_to: Mutex::new(0),
                pin_cv: Condvar::new(),
            }),
            pause: Mutex::new(pause),
            vision: Mutex::new(None),
            core: FairMutex::new(Core {
                backend: self.backend,
                cached: Arc::new(Vec::new()),
                cached_len: 0,
                rope_dirty: false,
                spec: None,
                view,
            }),
        })
    }
}

/// One slot's generation loop. See the module documentation.
pub struct Engine {
    model: Arc<dyn Model>,
    tokenizer: Arc<Tokenizer>,
    vocab_size: usize,
    eos_ids: BTreeSet<i32>,
    template: Format,
    queue_timeout_ms: u64,
    empty_prompt_token: i32,
    paged: bool,
    pool: Option<Arc<KvPool>>,
    clock: Arc<dyn Clock>,
    last_active: AtomicI64,
    view: Arc<View>,
    jump_forward: AtomicBool,
    closed: AtomicBool,
    saves: Arc<SaveShared>,
    pause: Mutex<Option<Arc<dyn PauseControl>>>,
    vision: Mutex<Option<(Arc<dyn MediaVision>, bool)>>,
    core: FairMutex<Core>,
}

/// The positions' tokens: the first `n` of `prompt` followed by `emitted` (the tokens whose rows the cache holds), as `u32`.
fn history_of(prompt: &[i32], emitted: &[i32], n: usize) -> Vec<u32> {
    (0..n).map(|i| if i < prompt.len() { prompt[i] as u32 } else { emitted[i - prompt.len()] as u32 }).collect()
}

/// A reborrow of the optional constraint with the trait-object lifetime shortened (`&mut` is invariant, so `as_deref_mut`
/// alone would keep it `'static`).
fn con_mut(c: &mut Option<Box<dyn TokenConstraint>>) -> Option<&mut dyn TokenConstraint> {
    c.as_mut().map(|b| &mut **b as &mut dyn TokenConstraint)
}

fn sp_mut<'a>(s: &'a mut Option<&mut dyn Speculation>) -> Option<&'a mut dyn Speculation> {
    s.as_mut().map(|b| &mut **b as &mut dyn Speculation)
}

fn to_u32(t: &[i32]) -> Vec<u32> {
    t.iter().map(|&x| x as u32).collect()
}

/// The byte index of the earliest occurrence of any non-empty stop string (Java `findStop`).
fn find_stop(s: &str, stops: &[String]) -> Option<usize> {
    stops.iter().filter(|st| !st.is_empty()).filter_map(|st| s.find(st.as_str())).min()
}

/// The output of one sequence as it is produced: tokens, streamed text, stop strings, logprobs (Java `Out`).
struct Out<'a> {
    p: &'a SamplingParams,
    index: usize,
    lps: Option<Vec<TokenLogprob>>,
    top: usize,
    vocab: usize,
    /// The longest stop string in UTF-16 units (Java `String.length()`); decides how much text is held back.
    max_stop: usize,
    out: Vec<i32>,
    dec: StreamDecoder<'a>,
    text: String,
    /// Text held back because it could be the start of a stop string.
    pending: String,
    finish: FinishReason,
    stop_hit: bool,
    jumped: usize,
}

impl Out<'_> {
    fn emit_text(&mut self, sink: &mut dyn ChoiceSink, s: &str) -> Result<()> {
        if s.is_empty() {
            return Ok(());
        }
        self.text.push_str(s);
        sink.text(self.index, s)?;
        Ok(())
    }

    /// Appends a token that is not end-of-sequence: penalties (unless the sampler saw it already), constraint, logprob,
    /// speculation history, text and stop strings. Returns true when a stop string ended the output.
    #[allow(clippy::too_many_arguments)]
    fn emit(
        &mut self,
        sink: &mut dyn ChoiceSink,
        sampler: &mut Sampler,
        con: Option<&mut dyn TokenConstraint>,
        sp: Option<&mut dyn Speculation>,
        tok: i32,
        pre_accepted: bool,
        raw: Option<&[f32]>,
    ) -> Result<bool> {
        if !pre_accepted {
            sampler.accept(tok);
        }
        if let Some(c) = con {
            c.accept(tok)?;
        }
        if let (Some(lps), Some(raw)) = (self.lps.as_mut(), raw) {
            let lp = TokenLogprob::of(raw, self.vocab, tok, self.top);
            sink.token(self.index, &lp)?;
            lps.push(lp);
        }
        self.out.push(tok);
        if let Some(sp) = sp {
            sp.on_token(tok);
        }
        let piece = self.dec.push(tok); // id-based: lets the decoder apply the first-token rules (Metaspace)
        if !piece.is_empty() {
            self.pending.push_str(&piece);
            if let Some(hit) = find_stop(&self.pending, &self.p.stop) {
                let head = self.pending[..hit].to_string();
                self.emit_text(sink, &head)?;
                self.pending.clear();
                self.stop_hit = true;
                self.finish = FinishReason::Stop;
                return Ok(true);
            }
            // hold back maxStop - 1 UTF-16 units; never split a character (Java could split a surrogate pair)
            let keep = if self.max_stop == 0 { 0 } else { self.max_stop - 1 };
            let total: usize = self.pending.chars().map(char::len_utf16).sum();
            if total > keep {
                let emit_units = total - keep;
                let mut units = 0;
                let mut cut = 0;
                for (i, ch) in self.pending.char_indices() {
                    if units + ch.len_utf16() > emit_units {
                        break;
                    }
                    units += ch.len_utf16();
                    cut = i + ch.len_utf8();
                }
                if cut > 0 {
                    let head = self.pending[..cut].to_string();
                    self.emit_text(sink, &head)?;
                    self.pending.drain(..cut);
                }
            }
        }
        Ok(false)
    }
}

/// What the decode loops share.
struct Run<'a> {
    prompt: &'a [i32],
    media: Option<&'a MediaPrompt>,
    ctx: usize,
    batch: usize,
    max_tokens: usize,
    logits: Vec<f32>,
    /// The model's logits before the sampler changes them (for logprobs).
    raw: Option<Vec<f32>>,
    sampler: Sampler,
    con: Option<Box<dyn TokenConstraint>>,
    jump: bool,
    exact: bool,
    cancelled: &'a dyn Fn() -> bool,
}

impl Engine {
    /// Starts configuring an engine for `backend` (one slot of a model): `core` is the model's `Architecture::core()`,
    /// `eos_ids` the end-of-sequence ids known from config files.
    pub fn builder(backend: impl Into<SlotBackend>, tokenizer: Arc<Tokenizer>, core: &ModelCore, eos_ids: &[i32]) -> EngineBuilder {
        EngineBuilder {
            backend: backend.into(),
            tokenizer,
            vocab_size: core.vocab_size,
            model_type: core.model_type.clone(),
            config_eos: core.eos_token_ids.clone(),
            eos_ids: eos_ids.to_vec(),
            queue_timeout_ms: 0,
            template: None,
            clock: Arc::new(SystemClock),
        }
    }

    // ------------------------------------------------------------------ accessors

    pub fn tokenizer(&self) -> &Arc<Tokenizer> {
        &self.tokenizer
    }

    pub fn template(&self) -> &Format {
        &self.template
    }

    /// The shared model of this engine's slot.
    pub fn model(&self) -> &Arc<dyn Model> {
        &self.model
    }

    /// The token ids that end generation (end-of-sequence plus the template's end-of-turn ids), ascending.
    pub fn stop_token_ids(&self) -> &BTreeSet<i32> {
        &self.eos_ids
    }

    pub fn queue_timeout_ms(&self) -> u64 {
        self.queue_timeout_ms
    }

    /// Whether the slot has a paged KV cache (`backend.kv-paged`).
    pub fn is_paged(&self) -> bool {
        self.paged
    }

    /// The pool of a paged slot.
    pub fn kv_pool(&self) -> Option<&Arc<KvPool>> {
        self.pool.as_ref()
    }

    pub fn clock(&self) -> &Arc<dyn Clock> {
        &self.clock
    }

    /// Whether a request is running (or the lock is otherwise held) right now.
    pub fn busy(&self) -> bool {
        self.core.is_locked()
    }

    /// Jump-forward under constraints (docs/17 §17.7): on by default; off makes the model write every token itself.
    pub fn set_jump_forward(&self, on: bool) {
        self.jump_forward.store(on, Ordering::Relaxed);
    }

    /// Turns speculative decoding on (a [`Speculation`], E5) or off (`None`). Waits for a running request.
    pub fn set_speculation(&self, s: Option<Box<dyn Speculation>>) -> Result<()> {
        let mut h = self.acquire()?;
        if let Some(mut old) = h.spec.take() {
            old.close();
        }
        h.spec = s;
        Ok(())
    }

    /// Java `Engine.enableSpeculation(cfg, draft)`: turns on the concrete [`Speculator`] for this slot. Returns false (and
    /// closes `draft`, with a note) when the mode is off or the backend cannot roll its state back. The engine owns the
    /// draft model from then on.
    pub fn enable_speculation(&self, cfg: super::speculator::Config, draft: Option<super::draft::DraftModel>) -> Result<bool> {
        self.enable_speculation_with(cfg, draft, super::speculator::SpeculatorOptions::default())
    }

    /// [`enable_speculation`](Self::enable_speculation) with explicit options (tests set adaptive switches without touching
    /// the process environment).
    pub fn enable_speculation_with(
        &self,
        cfg: super::speculator::Config,
        mut draft: Option<super::draft::DraftModel>,
        options: super::speculator::SpeculatorOptions,
    ) -> Result<bool> {
        if cfg.mode == super::speculator::Mode::Off {
            if let Some(mut d) = draft.take() {
                d.close();
            }
            return Ok(false);
        }
        let mut h = self.acquire()?;
        if !super::speculator::supported_mode(&h.backend, cfg.mode) {
            let what = if cfg.mode == super::speculator::Mode::Mtp {
                "has no multi-token-prediction head it can run"
            } else {
                "cannot roll back its state"
            };
            eprintln!(
                "note: engine.speculative={} is ignored: {} {what}",
                cfg.mode.as_str().to_lowercase(),
                h.backend.name()
            );
            if let Some(mut d) = draft.take() {
                d.close();
            }
            return Ok(false);
        }
        let vocab = self.vocab_size.min(self.tokenizer.vocab_size());
        let stop_ids: std::collections::HashSet<i32> = self.eos_ids.iter().copied().collect();
        let spec = super::speculator::Speculator::new_with_options(
            cfg,
            &mut h.backend,
            draft,
            self.vocab_size,
            vocab,
            stop_ids,
            options,
        )?;
        if let Some(mut old) = h.spec.take() {
            old.close();
        }
        h.spec = Some(Box::new(spec));
        Ok(true)
    }

    /// The batch group's pause protocol for this slot (E3); `SlotPool` pauses background generations through it.
    pub fn set_pause_control(&self, p: Option<Arc<dyn PauseControl>>) {
        *self.pause.lock() = p;
    }

    pub fn pause_control(&self) -> Option<Arc<dyn PauseControl>> {
        self.pause.lock().clone()
    }

    /// Gives the engine a vision context for its model (`Engine.setVision`): prompts may then contain pictures
    /// (`vision()`, `generate_media`). Engines that run on the same weights share one context; the one that `owns` it
    /// closes it.
    pub fn set_vision(&self, v: Option<Arc<dyn MediaVision>>, owns: bool) {
        *self.vision.lock() = v.map(|v| (v, owns));
    }

    /// The vision context, or `None` when the loaded model cannot see pictures.
    pub fn vision(&self) -> Option<Arc<dyn MediaVision>> {
        self.vision.lock().as_ref().map(|(v, _)| v.clone())
    }

    /// Runs `f` on the backend under the engine lock (waits for a running request, honouring the queue timeout).
    pub fn with_backend<R>(&self, f: impl FnOnce(&mut SlotBackend) -> R) -> Result<R> {
        let mut h = self.acquire()?;
        Ok(f(&mut h.backend))
    }

    /// Whether this slot's backend is a member of a batch group (Java `backend() instanceof BatchGroup.Member`).
    pub fn is_batched(&self) -> bool {
        self.core.lock().backend.is_member()
    }

    /// The slot's batch group, if it is a member of one (Java `((BatchGroup.Member) backend()).group()`).
    pub fn batch_group(&self) -> Option<super::batch_group::BatchGroup> {
        match &self.core.lock().backend {
            SlotBackend::Member(m) => Some(m.group()),
            SlotBackend::Plain(_) => None,
        }
    }

    /// Renders a conversation to prompt ids with the family template (content cannot inject control tokens), through
    /// `cache` when given (the ids are the same either way).
    pub fn render_chat(&self, messages: &[Message], enable_thinking: bool, cache: Option<&PromptCache>) -> Result<Vec<i32>> {
        Ok(self.template.render_tokens_cached(&self.tokenizer, messages, true, enable_thinking, cache)?)
    }

    // ------------------------------------------------------------------ the lock

    fn acquire(&self) -> Result<Held<'_>> {
        let g = if self.queue_timeout_ms == 0 {
            self.core.lock()
        } else {
            self.core.try_lock_for(Duration::from_millis(self.queue_timeout_ms)).ok_or_else(|| {
                EngineError::Overloaded(format!("engine busy: no capacity after waiting {} ms", self.queue_timeout_ms))
            })?
        };
        Ok(Held { g, last: &self.last_active, clock: &*self.clock })
    }

    fn try_acquire(&self) -> Option<Held<'_>> {
        self.core.try_lock().map(|g| Held { g, last: &self.last_active, clock: &*self.clock })
    }

    // ------------------------------------------------------------------ the prefix cache

    /// How many leading tokens of `prompt` (as [`prepare_prompt`](Self::prepare_prompt) returns it) are already in the KV
    /// cache, i.e. would not be prefilled again. A snapshot: another request may change it at any time. While a request
    /// runs here only the cached length (0) is known, and the pool's tree is not consulted.
    pub fn cached_prefix(&self, prompt: &[i32]) -> usize {
        let c = self.view.tokens.lock().clone();
        let len = self.view.len.load(Ordering::Acquire);
        let n = len.min(c.len()).min(prompt.len().saturating_sub(1));
        let mut i = 0;
        while i < n && c[i] == prompt[i] {
            i += 1;
        }
        let reuse = self.model.supports_prefix_reuse();
        let mut own = if !reuse && i < len { 0 } else { i };
        if self.paged && reuse && prompt.len() > 1 {
            // a probe is not use of the engine: no `Held`, which would refresh `last_active` and keep the idle sweeper away
            if let Some(g) = self.core.try_lock() {
                let found = g.backend.paged_ref(|ps| ps.map_or(0, |p| p.match_prefix(prompt, prompt.len() - 1)));
                own = own.max(found); // blocks of any slot or conversation
            }
        }
        own
    }

    /// How many positions the cache holds now (0 while a request is running).
    pub fn cached_length(&self) -> usize {
        self.view.len.load(Ordering::Acquire)
    }

    /// The tokens whose keys and values are in the cache now.
    pub fn cached_tokens(&self) -> Vec<i32> {
        let c = self.view.tokens.lock().clone();
        let n = self.view.len.load(Ordering::Acquire).min(c.len());
        c[..n].to_vec()
    }

    /// The ids the model will actually see for a prompt: the family's BOS token in front when the model expects one and an
    /// empty prompt becomes a single EOS. `generate` applies this itself; callers that enforce the context limit must
    /// measure the prepared prompt. Idempotent.
    pub fn prepare_prompt(&self, prompt: &[i32]) -> Result<Vec<i32>> {
        let bos = self.tokenizer.prompt_bos();
        if bos >= 0 && (prompt.is_empty() || prompt[0] != bos) {
            let mut v = Vec::with_capacity(prompt.len() + 1);
            v.push(bos);
            v.extend_from_slice(prompt);
            return Ok(v);
        }
        if prompt.is_empty() {
            if self.empty_prompt_token < 0 {
                return Err(EngineError::invalid("empty prompt, and the model has no EOS token to start from"));
            }
            return Ok(vec![self.empty_prompt_token]);
        }
        Ok(prompt.to_vec())
    }

    // ------------------------------------------------------------------ generate

    /// Generates from text (tokenized in full).
    pub fn generate_str(&self, prompt: &str, p: &SamplingParams, sink: &mut dyn FnMut(&str) -> io::Result<()>, cancelled: &dyn Fn() -> bool) -> Result<Completion> {
        self.generate(&self.tokenizer.encode(prompt), p, sink, cancelled)
    }

    /// Generates from already-tokenized prompt ids. `cancelled` is polled when generation starts, between prefill chunks
    /// and before every token; generation then stops with `Cancelled` (a prefill stopped half-way stays cached).
    pub fn generate(&self, prompt: &[i32], p: &SamplingParams, sink: &mut dyn FnMut(&str) -> io::Result<()>, cancelled: &dyn Fn() -> bool) -> Result<Completion> {
        let mut s = TextSink(sink);
        let mut r = self.generate_choices(prompt, p, &Decoding::none(), 1, Some(&mut s), cancelled)?;
        Ok(r.remove(0))
    }

    /// Generates `n` independent completions of one prompt (OpenAI `n` / `best_of`), one after the other under a single hold
    /// of the engine: the prompt is prefilled once, each further choice reuses it from the prefix cache and recomputes only
    /// its last token. Choice `i` of a seeded request samples with seed `seed + i`; an unseeded one draws a fresh seed.
    pub fn generate_choices(&self, prompt: &[i32], p: &SamplingParams, d: &Decoding, n: usize, sink: Option<&mut dyn ChoiceSink>, cancelled: &dyn Fn() -> bool) -> Result<Vec<Completion>> {
        let prompt = self.prepare_prompt(prompt)?;
        self.run_choices(&prompt, None, p, d, n, sink, cancelled)
    }

    /// [`generate_choices`](Self::generate_choices) for a prompt with pictures (docs/20): the spans are fed as embeddings,
    /// everything else as ids. The prompt must be prepared already (BOS in place).
    pub fn generate_media(&self, prompt: &MediaPrompt, p: &SamplingParams, d: &Decoding, n: usize, sink: Option<&mut dyn ChoiceSink>, cancelled: &dyn Fn() -> bool) -> Result<Vec<Completion>> {
        if !prompt.spans().is_empty() && !self.model.supports_embeds() {
            return Err(EngineError::invalid(format!("{} cannot take image embeddings", self.model.name())));
        }
        if d.prompt_logprobs {
            return Err(EngineError::invalid("prompt logprobs (echo) are not available for a prompt with images"));
        }
        self.run_choices(prompt.identity(), Some(prompt), p, d, n, sink, cancelled)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_choices(&self, prompt: &[i32], media: Option<&MediaPrompt>, p: &SamplingParams, d: &Decoding, n: usize, mut sink: Option<&mut dyn ChoiceSink>, cancelled: &dyn Fn() -> bool) -> Result<Vec<Completion>> {
        let mut h = self.acquire()?;
        let _scope = priority::enter(d.priority); // orders this request's waits for the device
        let mut results: Vec<Completion> = Vec::with_capacity(n);
        let mut prompt_lp: Option<Vec<Option<TokenLogprob>>> = None;
        let mut null = NullSink;
        for i in 0..n {
            let pi = if i == 0 || p.seed < 0 { p.clone() } else { p.with_seed(p.seed + i as i64) };
            let di = if i == 0 { d.clone() } else { Decoding { prompt_logprobs: false, ..d.clone() } };
            let s: &mut dyn ChoiceSink = match sink.as_mut() {
                Some(s) => &mut **s,
                None => &mut null,
            };
            s.start(i)?;
            let mut r = self.generate_locked(&mut h, prompt, media, &pi, &di, s, i, cancelled)?;
            if i == 0 {
                prompt_lp = r.prompt_logprobs.clone();
            } else if d.prompt_logprobs {
                r.prompt_logprobs = prompt_lp.clone(); // the prompt is the same for every choice: computed once
            }
            s.done(i, &r)?;
            results.push(r);
        }
        Ok(results)
    }

    /// Waits until no save reads positions `>= from` (they are about to be rewritten). Called holding the lock.
    fn await_save(&self, from: usize) {
        let mut g = self.saves.saving_up_to.lock();
        while *g > from {
            self.saves.pin_cv.wait(&mut g);
        }
    }

    fn cancelled_result(prompt_len: usize, reuse: usize, prefill_ms: f64) -> Completion {
        Completion {
            text: String::new(),
            tokens: Vec::new(),
            finish_reason: FinishReason::Cancelled,
            stats: Stats { prompt_tokens: prompt_len, cached_tokens: reuse, generated_tokens: 0, prefill_ms, decode_ms: 0.0, drafted_tokens: 0, accepted_tokens: 0, forced_tokens: 0 },
            logprobs: None,
            prompt_logprobs: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_locked(&self, core: &mut Core, prompt: &[i32], media: Option<&MediaPrompt>, p: &SamplingParams, d: &Decoding, sink: &mut dyn ChoiceSink, index: usize, cancelled: &dyn Fn() -> bool) -> Result<Completion> {
        let ctx = self.model.context_length();
        if prompt.len() >= ctx {
            return Err(EngineError::invalid(format!("prompt has {} tokens, context is {ctx}", prompt.len())));
        }
        if cancelled() {
            // the client went away while this request was queued
            return Ok(Self::cancelled_result(prompt.len(), 0, 0.0));
        }
        let vocab = self.vocab_size.min(self.tokenizer.vocab_size());
        let logits = vec![0f32; self.vocab_size];
        let sampler = Sampler::new(p.clone(), vocab, media.map_or(prompt, |m| m.tokens()), d.logit_bias.clone());
        // an end-of-sequence token is allowed exactly when the constrained output is complete (Sampler::sample_constrained)
        let con = d.constraint.as_ref().map(|f| f());
        let mut prompt_lp: Option<Vec<Option<TokenLogprob>>> = d.prompt_logprobs.then(|| Vec::with_capacity(prompt.len()));
        let prefix_reuse = self.model.supports_prefix_reuse();

        // prefix cache: reuse the longest common prefix, but always recompute at least the last token
        let mut reuse = 0;
        let max = core.cached_len.min(core.cached.len()).min(prompt.len() - 1);
        while reuse < max && core.cached[reuse] == prompt[reuse] {
            reuse += 1;
        }
        if !prefix_reuse && reuse < core.cached_len {
            reuse = 0; // a recurrent state cannot be rewound: only an exact extension of the cached tokens is reusable
        }
        if let Some(l) = prompt_lp.as_mut() {
            reuse = 0; // every prompt position's logits are needed
            l.push(None); // nothing predicts the first token
        }
        if core.has_kv_sequence() {
            // a paged cache: blocks other slots computed can be taken over
            let plain = media.is_none() && !core.rope_dirty && prompt_lp.is_none() && !core.backend.rope_positions_custom();
            let mut adopted: Option<usize> = None;
            core.backend.paged(|ps| {
                if let Some(ps) = ps {
                    ps.set_shareable(plain); // pictures, custom rotary positions: rows are not a function of the token ids alone
                    if plain && prefix_reuse {
                        let found = ps.match_prefix(prompt, prompt.len() - 1);
                        if found > reuse {
                            adopted = Some(ps.adopt(prompt, found)); // shared blocks are retained, not copied
                        }
                    }
                }
            });
            if let Some(a) = adopted {
                core.set_len(0);
                reuse = a;
                core.cached = Arc::new(prompt[..reuse].to_vec());
            }
        }
        self.await_save(reuse); // positions from reuse on are rewritten: a save still reading them finishes first
        // the KV cache is about to be overwritten: should forward (or the sink) fail, nothing of it can be trusted, so the
        // bookkeeping stays invalid until this request completes and sets it again below
        core.set_len(0);
        if let Some(m) = media {
            if m.non_causal() {
                // a picture that attends both ways is fed whole, from its first token
                if let Some(inside) = m.span_at(reuse) {
                    if reuse > inside.start {
                        reuse = inside.start;
                    }
                }
            }
        }
        self.apply_rope_positions(core, media, reuse)?;
        let t0 = self.clock.nanos();
        let mut pos = reuse;
        let batch = core.backend.max_batch();
        let _ = &batch;
        let prompt_u32 = to_u32(prompt);
        let mut logits = logits;
        while pos < prompt.len() {
            if pos > reuse && prompt_lp.is_none() && media.is_none() {
                // a scheduler may pause the conversation between two chunks (docs/25); what could not be brought back is
                // prefilled again
                let here = pos;
                pos = core.checkpoint(&|| prompt_u32[..here].to_vec(), pos, cancelled)?;
            }
            if pos > reuse && cancelled() {
                // the client gave up during a long prefill: keep what is done, so that a retry of the same prompt (agents
                // retry after a timeout) continues from here instead of starting over
                core.set_cache(prompt[..pos].to_vec(), pos);
                let cached = core.cached.clone();
                core.backend.paged(|ps| {
                    if let Some(ps) = ps {
                        ps.publish(&cached, pos);
                    }
                });
                return Ok(Self::cancelled_result(prompt.len(), reuse, (self.clock.nanos() - t0) as f64 / 1e6));
            }
            if let Some(l) = prompt_lp.as_mut() {
                pos = self.prefill_all(core, prompt, pos, &mut logits, vocab, d.top_logprobs, l)?;
                continue;
            }
            let mut n = batch.min(prompt.len() - pos);
            if let Some(m) = media {
                // pictures are fed as embeddings, the text between them as ids
                if let Some(sp0) = m.span_at(pos) {
                    let dim = sp0.dim();
                    if m.non_causal() && self.model.supports_bidirectional_span() {
                        if batch < sp0.length {
                            return Err(EngineError::invalid(format!(
                                "a picture of {} tokens attends to itself both ways and must fit in one pass, but the batch is {batch}: set backend.batch to at least {}",
                                sp0.length, sp0.length
                            )));
                        }
                        let last = if sp0.end() == prompt.len() { Some(&mut logits[..]) } else { None };
                        core.backend.forward_embeds_bidirectional(&sp0.embeds, sp0.length, sp0.start, last)?;
                        pos = sp0.end();
                        continue;
                    }
                    if m.non_causal() {
                        return Err(EngineError::invalid(format!(
                            "{} cannot attend both ways inside a picture, which this model needs (Gemma 3)",
                            self.model.name()
                        )));
                    }
                    let cnt = batch.min(sp0.end() - pos);
                    let off = (pos - sp0.start) * dim;
                    let ds: Option<Vec<&[f32]>> = sp0.deepstack.as_ref().map(|v| v.iter().map(|x| &x[off..]).collect());
                    let last = if pos + cnt == prompt.len() { Some(&mut logits[..]) } else { None };
                    core.backend.forward_embeds(&sp0.embeds[off..], cnt, pos, ds.as_deref(), last)?;
                    pos += cnt;
                    continue;
                }
                n = n.min(m.next_span_start(pos) - pos);
            }
            let last = pos + n == prompt.len();
            core.backend.forward(&prompt_u32[pos..pos + n], pos, if last { Some(&mut logits[..]) } else { None })?;
            pos += n;
        }
        let t1 = self.clock.nanos();
        core.backend.paged(|ps| {
            if let Some(ps) = ps {
                ps.publish(prompt, prompt.len()); // the prompt's blocks are final: other slots may share them from now on
            }
        });
        sink.prefilled(index, prompt_lp.as_deref())?;

        let max_tokens = (p.max_tokens as i64).min((ctx - prompt.len()) as i64).max(0) as usize;
        let exact = d.exact(); // every step's logits are needed here: no speculation, no pipelined greedy steps
        let raw = d.logprobs.then(|| vec![0f32; vocab]);
        // jump-forward: text the constraint forces is appended without sampling, fed in one pass
        let jump = con.is_some() && !exact && self.jump_forward.load(Ordering::Relaxed);
        let mut run = Run { prompt, media, ctx, batch, max_tokens, logits, raw, sampler, con, jump, exact, cancelled };
        let mut o = Out {
            p,
            index,
            lps: d.logprobs.then(Vec::new),
            top: d.top_logprobs,
            vocab,
            max_stop: p.stop.iter().map(|s| s.encode_utf16().count()).max().unwrap_or(0),
            out: Vec::new(),
            dec: StreamDecoder::with_tokenizer(&self.tokenizer),
            text: String::new(),
            pending: String::new(),
            finish: FinishReason::Length,
            stop_hit: false,
            jumped: 0,
        };
        let (drafted0, accepted0) = match core.spec.as_mut() {
            Some(sp) if !exact => {
                sp.begin(media.map_or(prompt, |m| m.tokens()));
                (sp.drafted(), sp.accepted())
            }
            _ => (0, 0),
        };
        let speculating = core.spec.is_some() && !exact;

        // greedy without penalties on a backend that can pick the argmax itself: each plain step is queued before the CPU
        // has seen the previous token (the device feeds its own argmax), so the GPU never waits for the CPU
        let piped = run.sampler.greedy_plain() && !exact && run.con.is_none() && !speculating;
        let pos = match if piped { self.try_pipe(core, &mut run, &mut o, sink, pos, vocab)? } else { None } {
            Some(p) => p,
            None => self.decode_plain(core, &mut run, &mut o, sink, pos)?,
        };
        if !o.stop_hit {
            // EOS, length or cancelled: release the held-back text plus any incomplete UTF-8 sequence
            let rest = format!("{}{}", o.pending, o.dec.flush());
            o.emit_text(sink, &rest)?;
        }
        let t2 = self.clock.nanos();

        // remember what is in the cache: prompt + generated tokens that were fed through forward()
        let fed = pos.min(prompt.len() + o.out.len());
        let mut cached: Vec<i32> = prompt[..fed.min(prompt.len())].to_vec();
        for i in 0..fed.saturating_sub(prompt.len()) {
            cached.push(o.out[i]);
        }
        core.set_cache(cached, fed);
        let cached = core.cached.clone();
        core.backend.paged(|ps| {
            if let Some(ps) = ps {
                ps.publish(&cached, fed);
            }
        });
        let (dr, ac) = match core.spec.as_ref() {
            Some(sp) if !exact => ((sp.drafted() - drafted0) as usize, (sp.accepted() - accepted0) as usize),
            _ => (0, 0),
        };
        let stats = Stats {
            prompt_tokens: prompt.len(),
            cached_tokens: reuse,
            generated_tokens: o.out.len(),
            prefill_ms: (t1 - t0) as f64 / 1e6,
            decode_ms: (t2 - t1) as f64 / 1e6,
            drafted_tokens: dr,
            accepted_tokens: ac,
            forced_tokens: o.jumped,
        };
        Ok(Completion { text: o.text, tokens: o.out, finish_reason: o.finish, stats, logprobs: o.lps, prompt_logprobs: prompt_lp })
    }

    /// Runs the pipelined greedy loop when the backend has a pipe (`None`: it has not, nothing was done).
    fn try_pipe(&self, core: &mut Core, run: &mut Run<'_>, o: &mut Out<'_>, sink: &mut dyn ChoiceSink, pos: usize, vocab: usize) -> Result<Option<usize>> {
        let Some(mut pipe) = core.backend.greedy_pipe(vocab) else { return Ok(None) };
        let r = Self::decode_pipe(&self.eos_ids, run, o, sink, pos, pipe.as_mut());
        let drained = pipe.drain(); // steps queued past the end write cache rows that are simply overwritten later
        let pos = r?;
        drained?;
        Ok(Some(pos))
    }

    /// The decode loop of the pipelined greedy path (plain steps only: no constraint, speculation, jump-forward).
    fn decode_pipe(eos: &BTreeSet<i32>, run: &mut Run<'_>, o: &mut Out<'_>, sink: &mut dyn ChoiceSink, mut pos: usize, pipe: &mut dyn jllm_model::backend::GreedyPipe) -> Result<usize> {
        let mut from_pipe = false; // the next token is the result of the oldest pipelined step
        while o.out.len() < run.max_tokens {
            if (run.cancelled)() {
                o.finish = FinishReason::Cancelled;
                break;
            }
            let tok = if from_pipe { pipe.next()? as i32 } else { run.sampler.sample(&mut run.logits) };
            if eos.contains(&tok) {
                o.finish = FinishReason::Stop;
                break;
            }
            if o.emit(sink, &mut run.sampler, None, None, tok, false, None)? {
                break;
            }
            if o.out.len() < run.max_tokens {
                if pipe.pending() == 0 {
                    pipe.submit(Some(tok as u32), pos)?; // else the step feeding tok at pos is already in flight
                }
                pos += 1;
                if o.out.len() + 1 < run.max_tokens {
                    pipe.submit(None, pos)?; // feeds the token the step above will choose
                }
                from_pipe = true;
            }
        }
        Ok(pos)
    }

    /// The decode loop: one token at a time with the slot's own forward pass, with checkpoints, constraints, jump-forward
    /// and the speculation hooks.
    fn decode_plain(&self, core: &mut Core, run: &mut Run<'_>, o: &mut Out<'_>, sink: &mut dyn ChoiceSink, mut pos: usize) -> Result<usize> {
        let Core { backend, spec, rope_dirty, .. } = core;
        let mut sp: Option<&mut dyn Speculation> = if run.exact { None } else { spec.as_mut().map(|b| &mut **b as &mut dyn Speculation) };
        let prompt = run.prompt;
        let batch = run.batch;
        let mut feed: Vec<u32> = if run.jump { vec![0; batch] } else { Vec::new() };
        let mut ready: Vec<i32> = Vec::new(); // tokens a verification pass already decided: ready[r_idx..), the first r_pre accepted
        let mut r_idx = 0;
        let mut r_pre = 0;
        while o.out.len() < run.max_tokens {
            if r_idx >= ready.len() && run.media.is_none() && !*rope_dirty {
                // between two steps: a scheduler may pause this conversation here (docs/25), its blocks going back to the
                // pool for a while; the cache holds the prompt and the emitted tokens that were fed, up to pos
                if pos >= prompt.len() && pos - prompt.len() <= o.out.len() {
                    let emitted = &o.out;
                    let upto = pos;
                    let valid = backend.checkpoint(&|| history_of(prompt, emitted, upto), pos, run.cancelled)?;
                    if valid < pos {
                        // the rows that could not be brought back are computed again, from the tokens
                        let history = history_of(prompt, &o.out, pos);
                        let mut p0 = valid;
                        while p0 < pos {
                            let cnt = batch.min(pos - p0);
                            backend.forward(&history[p0..p0 + cnt], p0, None)?;
                            p0 += cnt;
                        }
                    }
                }
            }
            if (run.cancelled)() {
                o.finish = FinishReason::Cancelled;
                break;
            }
            if run.con.as_ref().is_some_and(|c| c.must_end()) {
                // the constrained output is complete: end it
                o.finish = FinishReason::Stop;
                break;
            }
            let queued = r_idx < ready.len();
            if let Some(raw) = run.raw.as_mut() {
                let n = raw.len();
                raw.copy_from_slice(&run.logits[..n]);
            }
            let tok = if queued {
                ready[r_idx]
            } else {
                match con_mut(&mut run.con) {
                    Some(c) => {
                        let eos = &self.eos_ids;
                        run.sampler.sample_constrained(&mut run.logits, c, &|t| eos.contains(&t))
                    }
                    None => run.sampler.sample(&mut run.logits),
                }
            };
            if tok < 0 {
                // the constraint allows no token at all (a vocabulary without the needed bytes)
                o.finish = FinishReason::Stop;
                break;
            }
            let pre_accepted = queued && r_idx < r_pre;
            if queued {
                r_idx += 1;
            }
            if self.eos_ids.contains(&tok) {
                o.finish = FinishReason::Stop;
                break;
            }
            if o.emit(sink, &mut run.sampler, con_mut(&mut run.con), sp_mut(&mut sp), tok, pre_accepted, run.raw.as_deref())? {
                break;
            }
            if o.out.len() < run.max_tokens && r_idx >= ready.len() {
                // (a queued token's K/V is already in the cache)
                let mut n = 0usize;
                if run.jump {
                    let room = (batch as i64 - 1).min((run.max_tokens - o.out.len()) as i64).min(run.ctx as i64 - pos as i64 - 2).max(0) as usize;
                    let forced = run.con.as_ref().expect("jump needs a constraint").jump(&self.tokenizer, room);
                    feed[0] = tok as u32;
                    let mut stopped = false;
                    for f in forced {
                        if self.eos_ids.contains(&f) || o.emit(sink, &mut run.sampler, con_mut(&mut run.con), sp_mut(&mut sp), f, false, None)? {
                            stopped = true;
                            break;
                        }
                        n += 1;
                        feed[n] = f as u32;
                    }
                    if stopped {
                        break; // a stop string in the forced text
                    }
                    o.jumped += n;
                    if n > 0 && o.out.len() >= run.max_tokens {
                        break; // nothing more will be sampled: no need to feed
                    }
                }
                if n > 0 {
                    // tok and the forced tokens in one pass, like a prefill chunk
                    backend.forward(&feed[..=n], pos, Some(&mut run.logits))?;
                    pos += n + 1;
                    continue;
                }
                let remaining = run.max_tokens - o.out.len();
                let stepped = match sp_mut(&mut sp) {
                    Some(s) => s.step(backend, tok, pos, run.ctx, remaining, &mut run.sampler, con_mut(&mut run.con))?,
                    None => false,
                };
                if stepped {
                    let s = sp.as_ref().expect("stepped");
                    ready = s.ready().to_vec();
                    r_idx = 0;
                    r_pre = s.pre_accepted();
                    pos = s.new_pos();
                } else {
                    let t = if sp.is_some() { self.clock.nanos() } else { 0 };
                    backend.forward(&[tok as u32], pos, Some(&mut run.logits))?;
                    if let Some(s) = sp_mut(&mut sp) {
                        s.plain_step(self.clock.nanos() - t);
                    }
                    pos += 1;
                }
            }
        }
        Ok(pos)
    }

    /// Sets the backend's rotary positions for the slots a request is about to write (`reuse` on): the prompt's Qwen-VL
    /// positions when it has pictures, the plain ones when an earlier request left Qwen-VL positions behind.
    fn apply_rope_positions(&self, core: &mut Core, media: Option<&MediaPrompt>, reuse: usize) -> Result<()> {
        let rp = media.and_then(|m| m.rope());
        if rp.is_none() && !core.rope_dirty {
            return Ok(());
        }
        if !core.backend.set_rope_positions(reuse, rp)? {
            return Err(EngineError::invalid(format!("{} cannot use multimodal rotary positions", self.model.name())));
        }
        core.rope_dirty = rp.is_some();
        Ok(())
    }

    /// Prefills from `pos` with the logits of every position (`forward_all`, in chunks of at most 16 tokens so that the
    /// logits buffer stays small), recording each next prompt token's log-probability. The last position's logits go to
    /// `logits`. Returns the new position.
    #[allow(clippy::too_many_arguments)]
    fn prefill_all(&self, core: &mut Core, prompt: &[i32], pos: usize, logits: &mut [f32], vocab: usize, top: usize, prompt_lp: &mut Vec<Option<TokenLogprob>>) -> Result<usize> {
        let stride = logits.len();
        let n = 16.min(core.backend.max_batch()).min(prompt.len() - pos);
        let mut rows = vec![0f32; n * stride];
        core.backend.forward_all(&to_u32(&prompt[pos..pos + n]), pos, &mut rows, stride)?;
        for i in 0..n {
            let row = &rows[i * stride..(i + 1) * stride];
            let next = pos + i + 1;
            if next < prompt.len() {
                prompt_lp.push(Some(TokenLogprob::of(row, vocab, prompt[next], top)));
            } else {
                logits.copy_from_slice(row);
            }
        }
        Ok(pos + n)
    }

    // ------------------------------------------------------------------ sharing the cache between slots

    /// Takes over the part of `src`'s cache that `prompt` starts with, when that is longer than what this engine holds for it:
    /// the keys and values are copied from `src`'s slot (same model, same layout) instead of being prefilled. Both engines
    /// are locked meanwhile, in a fixed order (by address) so two engines adopting from each other cannot deadlock; a busy
    /// `src` is waited for. Returns the number of positions now shared that were not cached here before, 0 if none.
    pub fn adopt_prefix(&self, src: &Engine, prompt: &[i32]) -> Result<usize> {
        let format = self.model.state_format();
        if std::ptr::eq(self, src) || format.is_none() || format != src.model.state_format() || !Arc::ptr_eq(&self.model, &src.model) {
            return Ok(0);
        }
        let this_first = (self as *const Engine as usize) <= (src as *const Engine as usize);
        let (mut mine, mut theirs);
        if this_first {
            mine = self.acquire()?;
            theirs = src.acquire()?;
        } else {
            theirs = src.acquire()?;
            mine = self.acquire()?;
        }
        let have = self.cached_prefix_locked(&mut mine, prompt);
        // only rows the source's own cache holds can be copied (a paged tree match may be longer than its token list)
        let n = src.cached_prefix_unlocked_view(&theirs, prompt).min(theirs.cached_len).min(theirs.cached.len());
        if n <= have {
            return Ok(0);
        }
        self.await_save(0);
        mine.set_len(0);
        mine.backend.copy_state_from(&mut theirs.backend, n)?;
        let tokens = theirs.cached[..n].to_vec();
        mine.set_cache(tokens, n);
        Ok(n - have)
    }

    fn cached_prefix_locked(&self, core: &mut Core, prompt: &[i32]) -> usize {
        let n = core.cached_len.min(core.cached.len()).min(prompt.len().saturating_sub(1));
        let mut i = 0;
        while i < n && core.cached[i] == prompt[i] {
            i += 1;
        }
        let reuse = self.model.supports_prefix_reuse();
        let mut own = if !reuse && i < core.cached_len { 0 } else { i };
        if reuse && prompt.len() > 1 {
            let found = core.backend.paged_ref(|ps| ps.map_or(0, |p| p.match_prefix(prompt, prompt.len() - 1)));
            own = own.max(found);
        }
        own
    }

    fn cached_prefix_unlocked_view(&self, core: &Core, prompt: &[i32]) -> usize {
        let n = core.cached_len.min(core.cached.len()).min(prompt.len().saturating_sub(1));
        let mut i = 0;
        while i < n && core.cached[i] == prompt[i] {
            i += 1;
        }
        let reuse = self.model.supports_prefix_reuse();
        let mut own = if !reuse && i < core.cached_len { 0 } else { i };
        if reuse && prompt.len() > 1 {
            let found = core.backend.paged_ref(|ps| ps.map_or(0, |p| p.match_prefix(prompt, prompt.len() - 1)));
            own = own.max(found);
        }
        own
    }

    /// Gives this slot's blocks back to the pool (a paged cache) now that its request is over: the finished conversation stays
    /// findable through the prefix tree, but the slot no longer pins its blocks (docs/25). Does nothing while a request runs.
    pub fn release_cache(&self) {
        let Some(mut h) = self.try_acquire() else { return };
        if !h.has_kv_sequence() {
            return;
        }
        h.set_cache(Vec::new(), 0);
        h.backend.paged(|ps| {
            if let Some(ps) = ps {
                ps.clear();
            }
        });
    }

    /// Gives back the KV blocks of an idle slot (docs/24): when no request is running and the engine has been idle for at
    /// least `min_idle_ms`, its conversation's full blocks are published and its block table cleared. Never waits. Returns
    /// the number of blocks given up (0: nothing to release, busy, or a flat cache).
    pub fn release_kv(&self, min_idle_ms: u64) -> usize {
        if !self.paged {
            return 0;
        }
        let Some(mut h) = self.try_acquire() else { return 0 };
        let had = h.backend.paged(|ps| ps.map_or(0, |p| p.blocks()));
        if had == 0 || self.clock.nanos() - self.last_active.load(Ordering::Acquire) < (min_idle_ms as i64).saturating_mul(1_000_000) {
            return 0;
        }
        let n = h.cached_len.min(h.cached.len());
        let cached = h.cached.clone();
        h.backend.paged(|ps| {
            if let Some(ps) = ps {
                ps.publish(&cached, n);
                ps.clear();
            }
        });
        h.set_cache(Vec::new(), 0);
        had
    }

    /// The pool's `Reclaimer` entry (called with the pool's lock held, try-lock only): releases this idle slot's blocks
    /// through `g`. The conversation's full blocks were published when its request ended, so it stays findable.
    pub fn reclaim(&self, g: &mut PoolGuard<'_>) -> bool {
        let Some(mut h) = self.try_acquire() else { return false };
        let cleared = h.backend.paged(|ps| {
            let Some(ps) = ps else { return false };
            if ps.blocks() == 0 {
                return false;
            }
            g.clear(ps);
            true
        });
        if !cleared {
            return false;
        }
        h.set_cache(Vec::new(), 0);
        true
    }

    // ------------------------------------------------------------------ saved conversations

    /// Whether [`save_cache`](Self::save_cache) / [`load_cache`](Self::load_cache) work with this backend.
    pub fn can_persist_cache(&self) -> bool {
        self.model.state_format().is_some()
    }

    /// Saves the cached tokens and their rows to `file` (atomically), waiting for a running request first. `fingerprint`
    /// identifies the model and the settings that change its keys and values. Returns the positions saved (0: nothing cached,
    /// or the backend cannot save).
    pub fn save_cache(&self, file: &Path, fingerprint: &str) -> Result<usize> {
        match self.begin_save(file, fingerprint)? {
            Some(p) => p.write(),
            None => Ok(0),
        }
    }

    /// Starts saving the cache to `file`: takes the cached tokens under the engine lock and returns. When the backend can
    /// save while serving, the rows are written by [`PendingSave::write`], typically on a background thread while later
    /// requests run (they wait only if they would rewrite a row not written yet); otherwise they are written here, under the
    /// lock, and the returned save is already finished. Waits for an earlier save of this engine first.
    pub fn begin_save(&self, file: &Path, fingerprint: &str) -> Result<Option<PendingSave>> {
        let Some(format) = self.model.state_format() else { return Ok(None) };
        {
            let mut busy = self.saves.busy.lock();
            while *busy {
                self.saves.busy_cv.wait_for(&mut busy, Duration::from_secs(1));
                if self.closed.load(Ordering::Acquire) {
                    return Ok(None);
                }
            }
            *busy = true;
        }
        let mut handed_over = false;
        let r = (|| -> Result<Option<PendingSave>> {
            let mut h = self.acquire()?;
            let n = h.cached_len;
            if n == 0 || self.closed.load(Ordering::Acquire) {
                return Ok(None);
            }
            let header = Header { fingerprint: fingerprint.to_string(), format, tokens: h.cached[..n].to_vec() };
            let mk = |source| PendingSave { file: file.to_path_buf(), header: header.clone(), source: Some(source), shared: self.saves.clone() };
            if let Some(snap) = h.backend.snapshot_state(n)? {
                // paged: the blocks are retained, the rows are written later without pinning anything
                handed_over = true;
                return Ok(Some(mk(Source::Snapshot(snap))));
            }
            if self.model.can_save_while_serving() {
                if let Some(reader) = h.backend.state_reader() {
                    *self.saves.saving_up_to.lock() = n;
                    handed_over = true;
                    return Ok(Some(mk(Source::Reader(reader))));
                }
            }
            cache_file::write(file, &header, |w| h.backend.save_state(n, w))?;
            Ok(Some(PendingSave { file: file.to_path_buf(), header, source: None, shared: self.saves.clone() }))
        })();
        if !handed_over {
            self.saves.release();
        }
        r
    }

    /// Whether a save of this engine has begun and is still writing its rows.
    pub fn saving(&self) -> bool {
        *self.saves.busy.lock()
    }

    /// Replaces the cache with the one saved in `file`. [`load_cache_prefix`](Self::load_cache_prefix) without a limit.
    pub fn load_cache(&self, file: &Path, fingerprint: &str) -> Result<usize> {
        self.load_cache_prefix(file, fingerprint, usize::MAX)
    }

    /// Replaces the cache with the first `limit` positions (or all, when fewer) of the cache saved in `file`: a prompt that
    /// shares only a prefix with a saved conversation loads just that prefix (a backend that cannot load part of a file loads
    /// all of it, when it fits the context). Returns the positions restored. The current cache is unchanged unless the failure
    /// happened while reading the rows, in which case it is emptied.
    pub fn load_cache_prefix(&self, file: &Path, fingerprint: &str, limit: usize) -> Result<usize> {
        let Some(format) = self.model.state_format() else {
            return Err(EngineError::Io(io::Error::other(format!("{} cannot load a saved cache", self.model.name()))));
        };
        let mut h = self.acquire()?;
        let ctx = self.model.context_length();
        let mut loaded = 0usize;
        let header = cache_file::read(file, fingerprint, &format, |hdr, input| {
            let stored = hdr.tokens.len();
            let mut n = stored.min(limit.max(1));
            if n >= ctx {
                return Err(io::Error::other(format!("the saved cache holds {n} tokens, the context is {ctx}")).into());
            }
            self.await_save(0);
            h.set_len(0); // invalid until the whole state is in
            match h.backend.load_state_prefix(n, stored, input) {
                Err(jllm_base::Error::Unsupported(_)) => {
                    // nothing read yet: the whole file, if it fits
                    if stored >= ctx {
                        return Err(io::Error::other(format!("the saved cache holds {stored} tokens, the context is {ctx}")).into());
                    }
                    h.backend.load_state(stored, input)?;
                    n = stored;
                }
                r => r?,
            }
            loaded = n;
            Ok(())
        })?;
        h.set_cache(header.tokens[..loaded].to_vec(), loaded);
        let cached = h.cached.clone();
        h.backend.paged(|ps| {
            if let Some(ps) = ps {
                ps.publish(&cached, loaded); // the restored rows are final: other slots may share them
            }
        });
        Ok(loaded)
    }

    /// Waits for a save that is still writing (for at most a minute) and refuses new ones; the backend is freed on drop.
    pub fn close(&self) {
        self.closed.store(true, Ordering::Release);
        let mut busy = self.saves.busy.lock();
        let end = std::time::Instant::now() + Duration::from_secs(60);
        while *busy {
            if self.saves.busy_cv.wait_until(&mut busy, end).timed_out() {
                eprintln!("warning: closing the engine while a cache save is still writing");
                break;
            }
        }
        drop(busy);
        if let Some(mut c) = self.core.lock().spec.take() {
            c.close();
        }
        let vision = self.vision.lock().take();
        if let Some((v, true)) = vision {
            v.close();
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.close();
    }
}
