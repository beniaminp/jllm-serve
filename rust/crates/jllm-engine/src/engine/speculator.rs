//! Port of `engine/Speculator.java`: speculative decoding (prompt lookup, a draft model, or the model's own MTP head).
//!
//! Proposes a few tokens, verifies them with one multi-token target pass (`forward_all`), keeps the longest prefix the
//! target agrees with, and returns the tokens the sampler decided. The sampler's `verify` rule makes the output distribution
//! exact (greedy and sampled). The concrete implementation plugs into the [`Speculation`] trait of `speculation.rs`; the
//! target backend is passed to every `step` instead of being held.
//!
//! Java system properties become environment variables (camelCase split with underscores; the old concatenated spelling is
//! accepted too): `jllm.engine.adaptiveNgram` -> `JLLM_ENGINE_ADAPTIVE_NGRAM`, `jllm.engine.adaptiveDraft` ->
//! `JLLM_ENGINE_ADAPTIVE_DRAFT`, `jllm.engine.specDebug` -> `JLLM_ENGINE_SPEC_DEBUG`. [`SpeculatorOptions`] lets tests set
//! them without process-wide environment mutation.
#![forbid(unsafe_code)]

use super::batch_group::SlotBackend;
use super::draft::DraftModel;
use super::ngram::{NgramIndex, MAX_N};
use super::speculation::Speculation;
use crate::sampling::{Sampler, TokenConstraint};
use jllm_base::{Error, Result};
use std::collections::HashSet;
use std::fmt;
use std::time::Instant;

/// Java `Speculator.Mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Ngram,
    Draft,
    Mtp,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Off => "OFF",
            Mode::Ngram => "NGRAM",
            Mode::Draft => "DRAFT",
            Mode::Mtp => "MTP",
        }
    }

    /// Java `Mode.parse`: case-insensitive.
    pub fn parse(s: &str) -> Result<Mode> {
        match s.to_lowercase().as_str() {
            "off" | "false" | "no" | "0" => Ok(Mode::Off),
            "ngram" | "prompt-lookup" => Ok(Mode::Ngram),
            "draft" => Ok(Mode::Draft),
            "mtp" => Ok(Mode::Mtp),
            _ => Err(Error::invalid(format!("engine.speculative must be off, ngram, draft or mtp, got '{s}'"))),
        }
    }
}

impl fmt::Display for Mode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Java `Speculator.Config`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub mode: Mode,
    /// Most tokens proposed per pass (prompt lookup starts lower and adapts up to this).
    pub k: i32,
    /// Longest suffix n-gram looked up (prompt lookup).
    pub ngram_max: i32,
    /// Shortest suffix n-gram that may propose.
    pub ngram_min: i32,
    /// How many of the most recent tokens may be copied from (prompt lookup), 0 = all of them.
    pub window: i32,
}

impl Config {
    pub fn new(mode: Mode, k: i32, ngram_max: i32, ngram_min: i32, window: i32) -> Result<Config> {
        if k < 1 || ngram_max < 1 || ngram_min < 1 || ngram_min > ngram_max || window < 0 || ngram_max > MAX_N as i32 {
            return Err(Error::invalid(format!(
                "invalid speculation settings: {mode} k={k} ngram {ngram_min}..{ngram_max} window={window}"
            )));
        }
        Ok(Config { mode, k, ngram_max, ngram_min, window })
    }
}

/// The switches Java reads from system properties at construction.
#[derive(Clone, Copy, Debug)]
pub struct SpeculatorOptions {
    pub adaptive_ngram: bool,
    pub adaptive_draft: bool,
    pub debug: bool,
}

impl Default for SpeculatorOptions {
    fn default() -> Self {
        SpeculatorOptions::from_env()
    }
}

fn env_bool_false_means_off(primary: &str, fallback: &str, default: bool) -> bool {
    for name in [primary, fallback] {
        if let Ok(v) = std::env::var(name) {
            return v != "false";
        }
    }
    default
}

fn env_bool_true(primary: &str, fallback: &str) -> bool {
    for name in [primary, fallback] {
        if let Ok(v) = std::env::var(name) {
            return v.eq_ignore_ascii_case("true");
        }
    }
    false
}

impl SpeculatorOptions {
    pub fn from_env() -> SpeculatorOptions {
        SpeculatorOptions {
            adaptive_ngram: env_bool_false_means_off("JLLM_ENGINE_ADAPTIVE_NGRAM", "JLLM_ENGINE_ADAPTIVENGRAM", true),
            adaptive_draft: env_bool_false_means_off("JLLM_ENGINE_ADAPTIVE_DRAFT", "JLLM_ENGINE_ADAPTIVEDRAFT", true),
            debug: env_bool_true("JLLM_ENGINE_SPEC_DEBUG", "JLLM_ENGINE_SPECDEBUG"),
        }
    }
}

/// Java `Speculator.supported(Backend)`.
pub fn supported(backend: &SlotBackend) -> bool {
    backend.supports_prefix_reuse() && backend.max_batch() >= 2
}

/// Java `Speculator.supported(Backend, Mode)`.
pub fn supported_mode(backend: &SlotBackend, mode: Mode) -> bool {
    if mode == Mode::Mtp {
        backend.has_mtp() && backend.supports_rollback() && backend.max_batch() >= 2
    } else {
        supported(backend)
    }
}

/// Java `Speculator.PLAIN_STEPS`.
pub const PLAIN_STEPS: i32 = 16;
/// Java `Speculator.PROBE_EVERY`.
pub const PROBE_EVERY: i32 = 4;

/// Java `Speculator.CostModel`: chooses a draft length from measured costs.
///
/// With per-token acceptance probability α, a pass with k drafts yields on average E(k) = 1 + α + … + α^k tokens and
/// costs k·d + a + b·k (k draft steps of d each and one verification pass V(n) = a + b(n − 1)). The best k maximizes
/// E(k) / (k d + a + b k); when even that is below the plain decoding rate 1/p, speculation is paused.
#[derive(Clone, Debug)]
pub struct CostModel {
    acc: f64,
    exam: f64,
    draft_ns: f64,
    plain_ns: f64,
    s0: f64,
    s1: f64,
    s2: f64,
    sy: f64,
    s1y: f64,
    passes: i32,
}

impl Default for CostModel {
    fn default() -> Self {
        CostModel {
            acc: 1.2, // prior: alpha 0.6 over two positions
            exam: 2.0,
            draft_ns: -1.0,
            plain_ns: -1.0,
            s0: 0.0,
            s1: 0.0,
            s2: 0.0,
            sy: 0.0,
            s1y: 0.0,
            passes: 0,
        }
    }
}

impl CostModel {
    const DECAY: f64 = 0.9;
    const PRIOR_B: f64 = 0.36; // a pass's extra cost per position as a share of a, before data

    pub fn new() -> CostModel {
        CostModel::default()
    }

    /// Back to the prior acceptance (α 0.6): the next request is judged on its own passes.
    pub fn forget_acceptance(&mut self) {
        self.acc = 1.2;
        self.exam = 2.0;
    }

    pub fn acceptance(&mut self, accepted: i32, examined: i32) {
        self.acc = Self::DECAY * self.acc + f64::from(accepted);
        self.exam = Self::DECAY * self.exam + f64::from(examined);
    }

    pub fn draft(&mut self, nanos: i64, steps: i32) {
        let v = nanos as f64 / f64::from(steps);
        self.draft_ns = if self.draft_ns < 0.0 { v } else { 0.8 * self.draft_ns + 0.2 * v };
    }

    pub fn plain(&mut self, nanos: i64) {
        let n = nanos as f64;
        self.plain_ns = if self.plain_ns < 0.0 { n } else { 0.8 * self.plain_ns + 0.2 * n };
    }

    pub fn verify(&mut self, n: i32, nanos: i64) {
        let x = f64::from(n - 1);
        let y = nanos as f64;
        self.s0 = Self::DECAY * self.s0 + 1.0;
        self.s1 = Self::DECAY * self.s1 + x;
        self.s2 = Self::DECAY * self.s2 + x * x;
        self.sy = Self::DECAY * self.sy + y;
        self.s1y = Self::DECAY * self.s1y + x * y;
        self.passes += 1;
    }

    pub fn describe(&self, max: i32) -> String {
        if self.passes < 1 {
            return "no data".into();
        }
        let ab = self.fit();
        format!(
            "plain {:.1} ms, a {:.1} b {:.1} ms, alpha {:.2}, best k {}",
            self.plain_ns / 1e6,
            ab[0] / 1e6,
            ab[1] / 1e6,
            self.alpha(),
            self.best_k(max)
        )
    }

    pub fn alpha(&self) -> f64 {
        (self.acc / self.exam).clamp(0.0, 0.99)
    }

    /// {a, b} of V(n) = a + b (n - 1).
    pub fn fit(&self) -> [f64; 2] {
        let mx = self.s1 / self.s0;
        let my = self.sy / self.s0;
        let var = self.s2 / self.s0 - mx * mx;
        let mut a;
        let b;
        if var > 0.25 {
            b = (self.s1y / self.s0 - mx * my) / var;
            a = my - b * mx;
        } else if self.plain_ns > 0.0 {
            a = self.plain_ns.min(my);
            b = if mx > 0.0 { (my - a) / mx } else { Self::PRIOR_B * a };
        } else {
            a = my / (1.0 + Self::PRIOR_B * mx);
            b = Self::PRIOR_B * a;
        }
        if a.is_nan() || a <= 0.0 {
            a = (my / (1.0 + mx)).max(1.0);
        }
        [a, b.max(0.0)]
    }

    /// The best draft length in [1, max], 0 when no length beats plain decoding, -1 before there is data.
    pub fn best_k(&self, max: i32) -> i32 {
        if self.passes < 2 || self.draft_ns < 0.0 {
            return -1;
        }
        let ab = self.fit();
        let alpha = self.alpha();
        let plain = if self.plain_ns > 0.0 { self.plain_ns } else { ab[0] };
        let mut best_rate = 1.0 / plain;
        let mut best = 0;
        let mut e = 1.0f64;
        let mut ak = 1.0f64;
        for k in 1..=max {
            ak *= alpha;
            e += ak;
            let rate = e / (f64::from(k) * self.draft_ns + ab[0] + ab[1] * f64::from(k));
            if rate > best_rate {
                best_rate = rate;
                best = k;
            }
        }
        best
    }
}

/// Java `Speculator`: the concrete [`Speculation`] implementation.
pub struct Speculator {
    cfg: Config,
    draft: Option<DraftModel>,
    stop_ids: HashSet<i32>,
    stride: usize, // row stride of the verification logits (the target's vocabulary rows)
    vocab: usize,  // valid token ids
    max_drafts: usize,
    hist: Vec<i32>,
    len: usize,
    rows: Vec<f32>,
    row: Vec<f32>,
    feed: Vec<u32>,
    drafts: Vec<i32>,
    ready: Vec<i32>,
    ready_count: usize,
    pre_accepted: usize,
    new_pos: usize,
    misses: i32,
    cooldown: i32,
    drafted_total: i64,
    accepted_total: i64,
    k_now: usize,
    index: Option<NgramIndex>,
    gated: bool,
    options: SpeculatorOptions,
    cost: CostModel,
    unprofitable: i32,
    mtp_logits: Vec<f32>,
}

impl Speculator {
    /// Java `new Speculator(cfg, target, draft, stride, vocab, stopIds)`; options from the environment.
    pub fn new(
        cfg: Config,
        backend: &mut SlotBackend,
        draft: Option<DraftModel>,
        stride: usize,
        vocab: usize,
        stop_ids: HashSet<i32>,
    ) -> Result<Speculator> {
        Speculator::new_with_options(cfg, backend, draft, stride, vocab, stop_ids, SpeculatorOptions::default())
    }

    pub fn new_with_options(
        cfg: Config,
        backend: &mut SlotBackend,
        mut draft: Option<DraftModel>,
        stride: usize,
        vocab: usize,
        stop_ids: HashSet<i32>,
        options: SpeculatorOptions,
    ) -> Result<Speculator> {
        if cfg.mode == Mode::Off {
            return Err(Error::invalid("speculation is off"));
        }
        if cfg.mode == Mode::Draft && draft.is_none() {
            return Err(Error::invalid("engine.speculative=draft needs a draft model"));
        }
        if cfg.mode == Mode::Mtp && !supported_mode(backend, Mode::Mtp) {
            if let Some(mut d) = draft.take() {
                d.close();
            }
            return Err(Error::invalid(
                "engine.speculative=mtp needs a backend with a multi-token-prediction head",
            ));
        }
        let max_drafts = (cfg.k as usize).max(1).min(backend.max_batch().saturating_sub(1)).max(1);
        let gated = cfg.mode == Mode::Ngram && options.adaptive_draft && options.adaptive_ngram;
        let mut cost = CostModel::new();
        if gated {
            cost.draft(0, 1); // a lookup costs nothing next to a pass: the model only weighs verification against plain steps
        }
        let index = if cfg.mode == Mode::Ngram {
            Some(NgramIndex::new(cfg.ngram_min as usize, cfg.ngram_max as usize))
        } else {
            None
        };
        let mtp_logits = if cfg.mode == Mode::Mtp { vec![0.0; stride] } else { Vec::new() };
        if cfg.mode == Mode::Mtp {
            backend.enable_mtp(true)?;
        }
        Ok(Speculator {
            cfg,
            draft,
            stop_ids,
            stride,
            vocab,
            max_drafts,
            hist: vec![0; 256],
            len: 0,
            rows: vec![0.0; (max_drafts + 1) * stride],
            row: vec![0.0; stride],
            feed: vec![0; max_drafts + 1],
            drafts: vec![0; max_drafts],
            ready: vec![0; max_drafts + 1],
            ready_count: 0,
            pre_accepted: 0,
            new_pos: 0,
            misses: 0,
            cooldown: 0,
            drafted_total: 0,
            accepted_total: 0,
            k_now: 4.min(max_drafts),
            index,
            gated,
            options,
            cost,
            unprofitable: 0,
            mtp_logits,
        })
    }

    /// The draft length the cost model would choose now, -1 before it has measurements (for tests and logs).
    pub fn model_draft_length(&self) -> i32 {
        self.cost.best_k(self.max_drafts as i32)
    }

    fn on_token_inner(&mut self, tok: i32) {
        if self.len == self.hist.len() {
            let n = self.len * 2;
            self.hist.resize(n, 0);
        }
        self.hist[self.len] = tok;
        self.len += 1;
        if self.len >= 2 {
            if let Some(index) = self.index.as_mut() {
                index.add(&self.hist, self.len - 2);
            }
        }
    }

    fn lookup(&mut self, want: usize) -> usize {
        let end = self.len - 1;
        let min = if self.cfg.window > 0 { self.len as i64 - 1 - i64::from(self.cfg.window) } else { -1 };
        let n_min = self.cfg.ngram_min as usize;
        let n_max = (self.cfg.ngram_max as usize).min(end);
        if n_max < n_min {
            return 0;
        }
        let Some(index) = self.index.as_ref() else { return 0 };
        let mut n = n_max;
        loop {
            let e = index.find(&self.hist, end, n);
            if e >= 0 && i64::from(e) > min {
                let m = want.min(end - e as usize);
                let from = e as usize + 1;
                self.drafts[..m].copy_from_slice(&self.hist[from..from + m]);
                return m;
            }
            if n == n_min {
                break;
            }
            n -= 1;
        }
        0
    }

    fn strong_match(&self) -> bool {
        let n = self.cfg.ngram_max as usize;
        if !self.gated || self.len == 0 || self.len - 1 < n {
            return false;
        }
        let Some(index) = self.index.as_ref() else { return false };
        let e = index.find(&self.hist, self.len - 1, n);
        e >= 0 && (self.cfg.window <= 0 || i64::from(e) > self.len as i64 - 1 - i64::from(self.cfg.window))
    }

    fn mtp_propose(&mut self, backend: &mut SlotBackend, tok: i32, want: usize) -> Result<usize> {
        if want < 1 || !backend.mtp_ready() {
            return Ok(0);
        }
        backend.mtp_draft(tok as u32, &mut self.mtp_logits)?;
        let lim = self.vocab.min(self.mtp_logits.len());
        let mut best = 0usize;
        for i in 1..lim {
            if self.mtp_logits[i] > self.mtp_logits[best] {
                best = i;
            }
        }
        self.drafts[0] = best as i32;
        Ok(1)
    }
}

impl Speculation for Speculator {
    fn begin(&mut self, prompt: &[i32]) {
        // An agent's next request repeats the previous one and adds to it: keep the index of the common prefix.
        let mut keep = 0;
        let n = self.len.min(prompt.len());
        while keep < n && self.hist[keep] == prompt[keep] {
            keep += 1;
        }
        if let Some(index) = self.index.as_mut() {
            index.truncate(&self.hist, keep);
        }
        self.len = keep;
        self.misses = 0;
        self.cooldown = 0;
        if self.gated {
            self.cost.forget_acceptance(); // a new request may copy where the last one did not (and the other way round)
        }
        self.k_now = 4.min(self.max_drafts);
        for i in keep..prompt.len() {
            self.on_token_inner(prompt[i]);
        }
    }

    fn drafted(&self) -> u64 {
        self.drafted_total.max(0) as u64
    }

    fn accepted(&self) -> u64 {
        self.accepted_total.max(0) as u64
    }

    fn on_token(&mut self, tok: i32) {
        self.on_token_inner(tok);
    }

    fn plain_step(&mut self, nanos: i64) {
        self.cost.plain(nanos);
    }

    fn step(
        &mut self,
        backend: &mut SlotBackend,
        tok: i32,
        pos: usize,
        ctx: usize,
        remaining: usize,
        sampler: &mut Sampler,
        con: Option<&mut dyn TokenConstraint>,
    ) -> Result<bool> {
        let mode = self.cfg.mode;
        let adaptive = self.options.adaptive_draft;
        let gated = self.gated;
        // A draft model: the length the measured costs and acceptance rate make best (-1: not measured yet, then the
        // doubling rule below; 0: speculation does not pay at all right now).
        let best = if (mode == Mode::Draft && adaptive) || gated { self.cost.best_k(self.max_drafts as i32) } else { -1 };
        // (prompt lookup uses the model only to pause: the length is what the text supports, see k_now)
        let want_base = if best > 0 && !gated { best as i64 } else { self.k_now as i64 };
        let want_i = want_base
            .min(remaining as i64 - 1)
            .min(ctx as i64 - pos as i64 - 1);
        if want_i < 1 {
            return Ok(false);
        }
        let want = want_i as usize;
        if self.cooldown > 0 {
            // recent passes accepted nothing: plain steps for a while
            self.cooldown -= 1;
            return Ok(false);
        }
        if best == 0 {
            self.unprofitable += 1; // Java ++unprofitable
            if self.unprofitable % PROBE_EVERY != 0 && !self.strong_match() {
                self.cooldown = PLAIN_STEPS - 1; // plain steps (which also re-measure their cost), then look again
                return Ok(false);
            }
            // (every PROBE_EVERY-th time a pass is tried anyway: the text may have changed)
        }
        let t0 = Instant::now();
        let mut m = match mode {
            Mode::Ngram => self.lookup(want),
            Mode::Mtp => self.mtp_propose(backend, tok, want)?,
            Mode::Draft => {
                let d = self.draft.as_mut().expect("a draft model was given");
                d.propose(&self.hist, self.len, want, &mut self.drafts, self.vocab, &self.stop_ids)?
            }
            Mode::Off => unreachable!("an OFF speculator is never constructed"),
        };
        if let Some(d) = self.draft.as_ref() {
            let steps = d.last_steps();
            if steps > 0 {
                let nanos = t0.elapsed().as_nanos().min(i64::MAX as u128) as i64;
                self.cost.draft(nanos, steps as i32);
            }
        }

        // at[j]: the constraint after tok, d1..dj (checked on copies, so the caller's constraint is not touched)
        let mut at: Option<Vec<Box<dyn TokenConstraint>>> = None;
        if let Some(con) = con {
            if m >= 1 {
                let Some(first) = con.copy() else { return Ok(false) };
                let mut forks: Vec<Box<dyn TokenConstraint>> = Vec::with_capacity(m + 1);
                forks.push(first);
                let mut ok = 0usize;
                while ok < m {
                    let d = self.drafts[ok];
                    let stop = self.stop_ids.contains(&d);
                    let allowed = if stop { forks[ok].can_end() } else { forks[ok].allows(d) };
                    if !allowed {
                        break;
                    }
                    ok += 1;
                    if stop {
                        break; // nothing is verified after an end-of-sequence draft
                    }
                    let Some(mut next) = forks[ok - 1].copy() else { return Ok(false) };
                    next.accept(d)?;
                    forks.push(next);
                    if forks[ok].must_end() {
                        break; // the output is complete: nothing may follow
                    }
                }
                m = ok;
                at = Some(forks);
            }
        }
        if m < 1 {
            return Ok(false);
        }
        self.feed[0] = tok as u32;
        for i in 0..m {
            self.feed[i + 1] = self.drafts[i] as u32;
        }
        let t1 = Instant::now();
        let mtp = mode == Mode::Mtp;
        if mtp {
            backend.checkpoint_state()?; // the recurrent state goes through every fed token: kept to undo the rejected one
        }
        backend.forward_all(&self.feed[..=m], pos, &mut self.rows, self.stride)?;
        let verify_nanos = t1.elapsed().as_nanos().min(i64::MAX as u128) as i64;
        self.cost.verify((m + 1) as i32, verify_nanos);

        let mut acc = 0usize;
        let mut examined = 0i32;
        let mut ready_count = 0usize;
        let stride = self.stride;
        for j in 0..=m {
            let start = j * stride;
            self.row[..stride].copy_from_slice(&self.rows[start..start + stride]);
            let s = match at.as_mut() {
                None => {
                    if j < m {
                        sampler.verify(&mut self.row, self.drafts[j])
                    } else {
                        sampler.sample(&mut self.row)
                    }
                }
                Some(forks) => {
                    let stop_ids = &self.stop_ids;
                    let is_stop = |t: i32| stop_ids.contains(&t);
                    if j < m {
                        sampler.verify_constrained(&mut self.row, self.drafts[j], &mut *forks[j], &is_stop)
                    } else {
                        sampler.sample_constrained(&mut self.row, &mut *forks[j], &is_stop)
                    }
                }
            };
            self.ready[ready_count] = s;
            ready_count += 1;
            examined += if j < m { 1 } else { 0 };
            if s < 0 {
                break; // the constraint allows nothing (the engine ends the output there)
            }
            if j < m && s == self.drafts[j] {
                acc += 1;
                if self.stop_ids.contains(&s) {
                    break; // the stream ends here: no point in sampling further rows
                }
                sampler.accept(s);
                continue;
            }
            break;
        }
        self.ready_count = ready_count;
        if mtp && acc < m {
            // the state ran through the rejected draft: back to after the accepted tokens
            backend.rollback_state(acc + 1)?;
        }
        self.cost.acceptance(acc as i32, examined);
        if self.options.debug {
            eprintln!(
                "spec {}: pass of {} took {:.1} ms, accepted {}; {}",
                mode,
                m + 1,
                verify_nanos as f64 / 1e6,
                acc,
                self.cost.describe(self.max_drafts as i32)
            );
        }
        // whole draft accepted: try longer ones next time; else as many as this text supported
        if acc == m {
            self.k_now = self.max_drafts.min(self.k_now.max(2 * m));
        } else {
            self.k_now = self.k_now.min(acc + 1).max(1);
        }
        if acc > 0 {
            self.misses = 0;
        } else {
            // a pass that gained nothing costs more than a plain step: back off exponentially (1, 3, 7, 15 steps)
            self.misses += 1;
            self.cooldown = (1i32 << self.misses.min(4)) - 1;
        }
        self.pre_accepted = acc;
        self.new_pos = pos + 1 + acc;
        self.drafted_total += m as i64;
        self.accepted_total += acc as i64;
        Ok(true)
    }

    fn ready(&self) -> &[i32] {
        &self.ready[..self.ready_count]
    }

    fn pre_accepted(&self) -> usize {
        self.pre_accepted
    }

    fn new_pos(&self) -> usize {
        self.new_pos
    }

    fn close(&mut self) {
        if let Some(mut d) = self.draft.take() {
            d.close();
        }
    }
}

impl Drop for Speculator {
    fn drop(&mut self) {
        self.close();
    }
}
