//! Work package E5 (`Speculator`, `NgramIndex`, `DraftModel`): `SpeculationTest`, `DraftSpecTest` and `NgramIndexCheck`
//! re-expressed against the position-chained fake backend and the same mocked inputs; the real Qwen3-0.6B draft test
//! skips with a clear message until C6b provides the CPU multi-token verification path.
#![allow(clippy::needless_range_loop)]
mod common;
mod mock;

use jllm_engine::engine::*;
use jllm_engine::sampling::{Sampler, SamplingParams, TokenConstraint};
use jllm_model::backend::{Backend, GreedyPipe, Model, SlotState};
use jllm_model::Core as ModelCore;
use jllm_model::rope::RopePositions;
use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

const VOCAB: usize = 40;

fn greedy(max: i32) -> SamplingParams {
    SamplingParams::new(0f32, 0, 1f32, 0f32, 1f32, 0f32, 0f32, 1, max, vec![]).unwrap()
}

/// `java.util.Random` (the 48-bit LCG) for the exact `NgramIndexCheck` histories (seed 5).
struct JavaRandom {
    seed: u64,
}

impl JavaRandom {
    fn new(seed: u64) -> JavaRandom {
        JavaRandom { seed: (seed ^ 0x5DEECE66D) & ((1u64 << 48) - 1) }
    }
    fn next(&mut self, bits: u32) -> i32 {
        self.seed = (self.seed.wrapping_mul(0x5DEECE66D).wrapping_add(0xB)) & ((1u64 << 48) - 1);
        (self.seed >> (48 - bits)) as i32
    }
    fn next_int(&mut self, bound: i32) -> i32 {
        assert!(bound > 0);
        let r = self.next(31);
        let m = bound - 1;
        if (bound & m) == 0 {
            return ((i64::from(bound) * i64::from(r)) >> 31) as i32;
        }
        let mut u = r;
        loop {
            let nr = u % bound;
            if i64::from(u) - i64::from(nr) + i64::from(m) >= 0 {
                return nr;
            }
            u = self.next(31);
        }
    }
}

fn brute(h: &[i32], end: usize, n: usize) -> i32 {
    let e0 = end as i64 - 1;
    let mut e = e0;
    while e >= n as i64 - 1 {
        let mut eq = true;
        for j in 0..n {
            if h[(e as usize) - j] != h[end - j] {
                eq = false;
                break;
            }
        }
        if eq {
            return e as i32;
        }
        e -= 1;
    }
    -1
}

fn matches(h: &[i32], e: i32, end: usize, n: usize) -> bool {
    for j in 0..n {
        if h[(e as usize) - j] != h[end - j] {
            return false;
        }
    }
    e < end as i32
}

/// `NgramIndexCheck.run`: against a brute-force search, including a history cut back to a prefix and regrown.
#[test]
fn ngram_index_matches_brute_force_like_java() {
    let mut r = JavaRandom::new(5);
    let mut bad = 0usize;
    for _trial in 0..20 {
        let vocab = 3 + r.next_int(6); // small vocabularies repeat a lot
        let mut h = vec![0i32; 3000];
        let mut idx = NgramIndex::new(2, 8);
        let mut len = 0usize;
        for phase in 0..2 {
            if phase == 1 {
                // the next request shares only a prefix with this one
                len = r.next_int(len as i32) as usize;
                idx.truncate(&h, len);
            }
            for _i in 0..1500 {
                h[len] = r.next_int(vocab);
                len += 1;
                if len >= 2 {
                    idx.add(&h, len - 2);
                }
                for n in 2..=8 {
                    let want = brute(&h, len - 1, n);
                    let got = idx.find(&h, len - 1, n);
                    // the index keeps one occurrence per n-gram: it may miss an older one it overwrote, never return a
                    // wrong one, and always finds the latest one once the history has stopped changing
                    let ok = if got == -1 {
                        want == -1 || phase == 1
                    } else {
                        got == want || (phase == 1 && brute(&h, got as usize, n) >= -1 && matches(&h, got, len - 1, n))
                    };
                    if !ok {
                        bad += 1;
                    }
                }
            }
        }
    }
    assert_eq!(bad, 0, "n-gram index finds the latest earlier occurrence like a brute-force search ({bad} mismatches)");
}

/// `CostModelCheck.run`.
#[test]
fn cost_model_fits_the_pass_cost_and_picks_the_fastest_length_like_java() {
    let mut bad: Vec<String> = Vec::new();
    let ms = 1e6f64;
    let a = 39.2 * ms;
    let d = 8.0 * ms;
    for b_share in [0.55f64, 0.1] {
        let b = b_share * a;
        for alpha in [0.6f64, 0.9, 0.98] {
            let mut m = CostModel::new();
            for pass in 0..200 {
                let n = 2 + pass % 4; // passes of 2 to 5 positions
                m.verify(n, (a + b * f64::from(n - 1)) as i64);
                m.draft((3.0 * d) as i64, 3);
                m.plain(a as i64);
                m.acceptance((100.0 * alpha).round() as i32, 100);
            }
            let fit = m.fit();
            if (fit[0] - a).abs() > 0.01 * a || (fit[1] - b).abs() > 0.01 * a {
                bad.push(format!("fit a={:.1} b={:.1} ms, want {:.1}, {:.1}", fit[0] / ms, fit[1] / ms, a / ms, b / ms));
            }
            let mut want = 0;
            let mut best = 1.0 / a;
            for k in 1..=16 {
                let mut e = 0.0;
                for i in 0..=k {
                    e += alpha.powi(i);
                }
                let rate = e / (f64::from(k) * d + a + b * f64::from(k));
                if rate > best {
                    best = rate;
                    want = k;
                }
            }
            let got = m.best_k(16);
            if got != want {
                bad.push(format!("b = {b_share} a, alpha {alpha}: draft length {got}, want {want}"));
            }
        }
    }
    // prompt lookup as a gate (draft cost 0)
    for c in [[6.0f64, 0.5], [1.0, 0.4]] {
        let plain = 10.0 * ms;
        for alpha in [0.1f64, 0.7, 0.99] {
            let mut m = CostModel::new();
            m.draft(0, 1);
            for pass in 0..50 {
                let n = 2 + pass % 15;
                m.verify(n, (plain * (c[0] + c[1] * f64::from(n - 1))) as i64);
                m.plain(plain as i64);
                m.acceptance((100.0 * alpha).round() as i32, 100);
            }
            let got = m.best_k(16);
            let pays = alpha > 0.9 || (c[0] == 1.0 && alpha > 0.6);
            if pays != (got > 0) {
                bad.push(format!("lookup gate: a = {} steps, b = {}, alpha {alpha}: best k {got}", c[0], c[1]));
            }
        }
    }
    let mut m = CostModel::new();
    m.draft(0, 1);
    for pass in 0..20 {
        m.verify(2 + pass % 8, (12.0 * ms) as i64);
        m.plain((10.0 * ms) as i64);
        m.acceptance(0, 4);
    }
    if m.best_k(16) != 0 {
        bad.push("failing drafts must pause lookups".into());
    }
    m.forget_acceptance();
    if m.best_k(16) == 0 {
        bad.push("a new request starts from the prior acceptance, not from the last request's".into());
    }
    if CostModel::new().best_k(8) != -1 {
        bad.push("a cost model without measurements must leave the choice to the doubling rule (-1)".into());
    }
    assert!(bad.is_empty(), "the draft-length cost model: {bad:?}");
}

/// `SpeculationTest.samplerVerify`: the accept / resample rule of `Sampler.verify`, distributed as a plain sample.
#[test]
fn sampler_verify_follows_the_target_distribution() {
    let v = 6usize;
    let base = [2.0f32, 1.0, 0.5, 0.0, -1.0, 1.5];
    let mut p = [0f64; 6];
    let mut z = 0f64;
    for i in 0..v {
        z += (base[i] as f64).exp();
    }
    for i in 0..v {
        p[i] = (base[i] as f64).exp() / z;
    }
    let n = 200_000usize;
    for draft in [0i32, 3, 5] {
        let sp = SamplingParams::new(1.0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, 77, 8, vec![]).unwrap();
        let mut s = Sampler::new(sp, v, &[], None);
        let mut count = [0usize; 6];
        let mut accepted = 0usize;
        for _ in 0..n {
            let t = s.verify(&mut base.to_vec(), draft);
            count[t as usize] += 1;
            if t == draft {
                accepted += 1;
            }
        }
        let mut worst = 0f64;
        for i in 0..v {
            worst = worst.max((count[i] as f64 / n as f64 - p[i]).abs());
        }
        assert!(worst < 0.006, "verify(draft {draft}) follows the target distribution (max deviation {worst})");
        assert!(
            (accepted as f64 / n as f64 - p[draft as usize]).abs() < 0.006,
            "draft {draft} is accepted with probability p = {:.3} vs {:.3}",
            accepted as f64 / n as f64,
            p[draft as usize]
        );
    }
    // top-k / min-p: a draft outside the truncated distribution is always rejected, results stay inside it
    let cut = SamplingParams::new(1.0, 3, 1.0, 0.0, 1.0, 0.0, 0.0, 5, 8, vec![]).unwrap();
    let mut s = Sampler::new(cut, v, &[], None);
    for _ in 0..2000 {
        let t = s.verify(&mut base.to_vec(), 4);
        assert!(t == 0 || t == 1 || t == 5, "a draft outside the top-k set is rejected and the result stays in the set: {t}");
    }
    // greedy: accepted iff the draft is the argmax
    let mut g = Sampler::new(greedy(8), v, &[], None);
    assert_eq!(g.verify(&mut base.to_vec(), 0), 0);
    assert_eq!(g.verify(&mut base.to_vec(), 1), 0);
}

// ------------------------------------------------------------------------ the fake backend of SpeculationTest

struct FakeStats {
    forward_calls: AtomicUsize,
    tokens_fed: AtomicUsize,
}

struct FakeSlot {
    kv: Vec<i32>,
}

impl SlotState for FakeSlot {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct FakeModel {
    all_rows: bool,
    misleading: bool,
    hide_best: bool,
    reuse: bool,
    stats: FakeStats,
}

impl FakeModel {
    fn new(all_rows: bool) -> Arc<FakeModel> {
        Arc::new(FakeModel {
            all_rows,
            misleading: false,
            hide_best: false,
            reuse: true,
            stats: FakeStats { forward_calls: AtomicUsize::new(0), tokens_fed: AtomicUsize::new(0) },
        })
    }
    fn misleading() -> Arc<FakeModel> {
        Arc::new(FakeModel {
            all_rows: true,
            misleading: true,
            hide_best: false,
            reuse: true,
            stats: FakeStats { forward_calls: AtomicUsize::new(0), tokens_fed: AtomicUsize::new(0) },
        })
    }
    /// `DraftSpecTest.Misleading`: hides the best token at every position `p % 3 == 1`.
    fn misleading_hide() -> Arc<FakeModel> {
        Arc::new(FakeModel {
            all_rows: true,
            misleading: false,
            hide_best: true,
            reuse: true,
            stats: FakeStats { forward_calls: AtomicUsize::new(0), tokens_fed: AtomicUsize::new(0) },
        })
    }
    fn recurrent() -> Arc<FakeModel> {
        Arc::new(FakeModel {
            all_rows: true,
            misleading: false,
            hide_best: false,
            reuse: false,
            stats: FakeStats { forward_calls: AtomicUsize::new(0), tokens_fed: AtomicUsize::new(0) },
        })
    }
    fn forward_calls(&self) -> usize {
        self.stats.forward_calls.load(Ordering::SeqCst)
    }
}

fn slot_of_fake(s: &mut dyn SlotState) -> &mut FakeSlot {
    s.as_any_mut().downcast_mut::<FakeSlot>().expect("fake slot")
}

/// Token `t` at position `p` makes the next token near g = f(t[p], t[p-1], p): a bump of logits around g.
fn logits_at(kv: &[i32], p: usize, out: &mut [f32], base: usize, misleading: bool, hide_best: bool) {
    let mut g = kv[p].wrapping_mul(7).wrapping_add(3);
    if p.is_multiple_of(23) {
        g = g.wrapping_add(p as i32);
    }
    g = g % 20 + 8;
    for t in 0..VOCAB {
        let v = -((t as i32 - g).abs() as f32) * 1.1f32 - if t == 3 { 0.4f32 } else { 0f32 };
        out[base + t] = v;
    }
    if misleading && p % 5 == 4 {
        let k = kv[p].rem_euclid(VOCAB as i32) as usize;
        out[base + k] += 50f32;
    }
    if hide_best && p % 3 == 1 {
        let mut best = 0usize;
        for i in 1..VOCAB {
            if out[base + i] > out[base + best] {
                best = i;
            }
        }
        out[base + best] = f32::NEG_INFINITY;
    }
}

impl Model for FakeModel {
    fn name(&self) -> &str {
        "fake"
    }
    fn context_length(&self) -> usize {
        256
    }
    fn max_batch(&self) -> usize {
        16
    }
    fn supports_prefix_reuse(&self) -> bool {
        self.reuse
    }
    fn new_slot(&self) -> jllm_base::Result<Box<dyn SlotState>> {
        Ok(Box::new(FakeSlot { kv: vec![0; 256] }))
    }
    fn forward(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits: Option<&mut [f32]>) -> jllm_base::Result<()> {
        self.stats.forward_calls.fetch_add(1, Ordering::SeqCst);
        self.stats.tokens_fed.fetch_add(tokens.len(), Ordering::SeqCst);
        let s = slot_of_fake(slot);
        for (i, &t) in tokens.iter().enumerate() {
            s.kv[pos + i] = t as i32;
        }
        if let Some(out) = logits {
            logits_at(&s.kv, pos + tokens.len() - 1, out, 0, self.misleading, self.hide_best);
        }
        Ok(())
    }
    fn forward_all(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, out: &mut [f32], stride: usize) -> jllm_base::Result<()> {
        if !self.all_rows {
            let mut row = vec![0f32; stride];
            for i in 0..tokens.len() {
                self.forward(slot, &tokens[i..=i], pos + i, Some(&mut row))?;
                out[i * stride..(i + 1) * stride].copy_from_slice(&row);
            }
            return Ok(());
        }
        self.stats.forward_calls.fetch_add(1, Ordering::SeqCst);
        self.stats.tokens_fed.fetch_add(tokens.len(), Ordering::SeqCst);
        let s = slot_of_fake(slot);
        for (i, &t) in tokens.iter().enumerate() {
            s.kv[pos + i] = t as i32;
        }
        for i in 0..tokens.len() {
            logits_at(&s.kv, pos + i, out, i * stride, self.misleading, self.hide_best);
        }
        Ok(())
    }
    fn supports_embeds(&self) -> bool {
        false
    }
    fn forward_embeds(&self, _: &mut dyn SlotState, _: &[f32], _: usize, _: usize, _: Option<&[&[f32]]>, _: Option<&mut [f32]>) -> jllm_base::Result<()> {
        Err(jllm_base::Error::Unsupported("fake".into()))
    }
    fn forward_embeds_bidirectional(&self, _: &mut dyn SlotState, _: &[f32], _: usize, _: usize, _: Option<&mut [f32]>) -> jllm_base::Result<()> {
        Err(jllm_base::Error::Unsupported("fake".into()))
    }
    fn set_rope_positions(&self, _: &mut dyn SlotState, _: usize, p: Option<&RopePositions>) -> jllm_base::Result<bool> {
        Ok(p.is_none())
    }
    fn forward_batch(&self, _: &mut [jllm_model::backend::BatchRow<'_>]) -> jllm_base::Result<bool> {
        Ok(false)
    }
    fn forward_mixed(&self, _: &mut [jllm_model::backend::Segment<'_>]) -> jllm_base::Result<bool> {
        Ok(false)
    }
    fn greedy_pipe<'a>(&'a self, _slot: &'a mut dyn SlotState, _vocab: usize) -> Option<Box<dyn GreedyPipe + 'a>> {
        None
    }
}

fn fake_core() -> ModelCore {
    let mut c = mock::core();
    c.vocab_size = VOCAB;
    c.max_positions = 256;
    c
}

fn fake_engine(model: Arc<FakeModel>, spec: Option<(SpeculatorConfig, Option<DraftModel>, SpeculatorOptions)>) -> Engine {
    let backend = Backend::new(model).unwrap();
    let e = Engine::builder(backend, mock::tokenizer(), &fake_core(), &[39]).build().unwrap();
    if let Some((cfg, draft, opts)) = spec {
        assert!(e.enable_speculation_with(cfg, draft, opts).unwrap(), "speculation enabled");
    }
    e
}

fn generate(e: &Engine, prompt: &[i32], params: &SamplingParams) -> Completion {
    e.generate(prompt, params, &mut |_| Ok(()), mock::NEVER).unwrap()
}

/// `SpeculationTest.engine`: greedy output equals plain output, accepted tokens save passes, the cache is valid for a
/// follow-up request, max_tokens and penalties stay exact, sampled output has the target's distribution, recurrent
/// backends refuse speculation, and a misleading draft model still gives the plain output.
#[test]
fn speculation_engine_matches_plain_tokens() {
    let ng = SpeculatorConfig::new(SpeculatorMode::Ngram, 5, 3, 1, 4096).unwrap();
    let prompts: [Vec<i32>; 4] = [
        vec![5, 6, 7, 8, 5, 6, 7, 8, 5, 6],
        vec![1],
        vec![12, 13, 12, 13, 12, 13, 14, 12, 13],
        vec![20, 9, 2, 33, 4, 4, 4, 4],
    ];
    for all_rows in [true, false] {
        let mut drafted = 0usize;
        let mut accepted = 0usize;
        let mut equal_runs = 0usize;
        for prompt in &prompts {
            let plain_b = FakeModel::new(all_rows);
            let plain = fake_engine(plain_b.clone(), None);
            let spec_b = FakeModel::new(all_rows);
            let opts = SpeculatorOptions { adaptive_ngram: true, adaptive_draft: true, debug: false };
            let spec = fake_engine(spec_b.clone(), Some((ng, None, opts)));
            let a = generate(&plain, prompt, &greedy(60));
            let b = generate(&spec, prompt, &greedy(60));
            assert_eq!(a.tokens, b.tokens, "greedy ngram output equals plain output (prompt {} tokens)", prompt.len());
            assert_eq!(a.finish_reason, b.finish_reason);
            equal_runs += 1;
            drafted += b.stats.drafted_tokens;
            accepted += b.stats.accepted_tokens;
            if all_rows {
                assert_eq!(
                    spec_b.forward_calls(),
                    plain_b.forward_calls() - b.stats.accepted_tokens,
                    "each accepted draft token saves one pass ({} vs {}, accepted {})",
                    spec_b.forward_calls(),
                    plain_b.forward_calls(),
                    b.stats.accepted_tokens
                );
            }
            // the cached tokens are exactly the accepted ones: a follow-up request that extends the output reuses all of
            // them and still produces what a fresh engine would
            let mut ext = prompt.clone();
            ext.extend(&b.tokens);
            ext.push(7);
            ext.push(8);
            let c = generate(&spec, &ext, &greedy(30));
            let fresh = fake_engine(FakeModel::new(all_rows), None);
            let d = generate(&fresh, &ext, &greedy(30));
            assert_eq!(c.tokens, d.tokens, "a follow-up request on the cached tokens matches a fresh run (cached {} of {})", c.stats.cached_tokens, ext.len());
            assert!(c.stats.cached_tokens >= prompt.len(), "the follow-up reuses at least the prompt");
        }
        assert!(drafted > 0 && accepted > 0 && accepted <= drafted, "drafts were proposed and some accepted ({accepted}/{drafted})");
        assert_eq!(equal_runs, prompts.len());
    }

    // stop at EOS / max_tokens in the middle of a verified chunk
    for max in [1i32, 2, 3, 7, 20] {
        let prompt = vec![5, 6, 7, 8, 5, 6, 7, 8, 5, 6];
        let a = generate(&fake_engine(FakeModel::new(true), None), &prompt, &greedy(max));
        let opts = SpeculatorOptions { adaptive_ngram: true, adaptive_draft: true, debug: false };
        let b = generate(&fake_engine(FakeModel::new(true), Some((ng, None, opts))), &prompt, &greedy(max));
        assert_eq!(a.tokens, b.tokens, "max_tokens {max} respected under speculation");
        assert_eq!(b.tokens.len(), a.tokens.len());
    }

    // penalties see the accepted tokens in order: same output with a repetition + frequency penalty
    let pen = SamplingParams::new(0f32, 0, 1f32, 0f32, 1.3f32, 0.2f32, 0.4f32, 1, 50, vec![]).unwrap();
    for prompt in &prompts {
        let a = generate(&fake_engine(FakeModel::new(true), None), prompt, &pen);
        let opts = SpeculatorOptions { adaptive_ngram: true, adaptive_draft: true, debug: false };
        let b = generate(&fake_engine(FakeModel::new(true), Some((ng, None, opts))), prompt, &pen);
        assert_eq!(a.tokens, b.tokens, "greedy with penalties: identical output ({} tokens)", a.tokens.len());
    }

    // sampled: the joint distribution of the first three tokens is the same with and without speculation
    let runs = 20_000usize;
    let cycle = generate(&fake_engine(FakeModel::new(true), None), &[1], &greedy(40)).tokens;
    let mut prompt = vec![1i32];
    prompt.extend(&cycle);
    let mut hp: HashMap<i32, i32> = HashMap::new();
    let mut hq: HashMap<i32, i32> = HashMap::new();
    let mut hs: HashMap<i32, i32> = HashMap::new();
    let ep = fake_engine(FakeModel::new(true), None);
    // the fake backend's pass times are noise, which the cost model that pauses prompt lookup would act on: this check
    // runs the lookups at every match (Java: jllm.engine.adaptiveNgram=false)
    let opts = SpeculatorOptions { adaptive_ngram: false, adaptive_draft: true, debug: false };
    let es = fake_engine(FakeModel::new(true), Some((ng, None, opts)));
    let mut accepted_total = 0usize;
    let mut drafted_total = 0usize;
    for i in 0..runs {
        let temp = 0.45f32;
        let mk = |seed: i64| SamplingParams::new(temp, 0, 1f32, 0f32, 1f32, 0f32, 0f32, seed, 3, vec![]).unwrap();
        let a = generate(&ep, &prompt, &mk(1000 + i as i64));
        let q = generate(&ep, &prompt, &mk(900_000 + i as i64));
        let b = generate(&es, &prompt, &mk(500_000 + i as i64));
        *hp.entry(key(&a.tokens)).or_insert(0) += 1;
        *hq.entry(key(&q.tokens)).or_insert(0) += 1;
        *hs.entry(key(&b.tokens)).or_insert(0) += 1;
        accepted_total += b.stats.accepted_tokens;
        drafted_total += b.stats.drafted_tokens;
    }
    let tv = total_variation(&hp, &hs, runs);
    let noise = total_variation(&hp, &hq, runs);
    assert!(
        drafted_total > runs / 2 && accepted_total > 0,
        "sampled runs speculated ({accepted_total}/{drafted_total})"
    );
    assert!(
        tv < noise * 1.35 + 0.01,
        "sampled 3-token distribution with speculation matches the target's (total variation {tv:.4} vs {noise:.4} between two plain runs)"
    );

    // a backend that cannot roll back keeps speculation off
    let recurrent = Backend::new(FakeModel::recurrent()).unwrap();
    let er = Engine::builder(recurrent, mock::tokenizer(), &fake_core(), &[39]).build().unwrap();
    assert!(!er.enable_speculation(ng, None).unwrap(), "speculation is refused for a backend that cannot roll back");

    // a draft model: a second fake backend that agrees with the target except at some positions
    let dc = SpeculatorConfig::new(SpeculatorMode::Draft, 4, 3, 1, 4096).unwrap();
    for pr in &prompts {
        let dm = DraftModel::new(Backend::new(FakeModel::misleading()).unwrap(), VOCAB, None);
        let ed = fake_engine(FakeModel::new(true), Some((dc, Some(dm), SpeculatorOptions::default())));
        let a = generate(&fake_engine(FakeModel::new(true), None), pr, &greedy(40));
        let b = generate(&ed, pr, &greedy(40));
        assert_eq!(
            a.tokens, b.tokens,
            "greedy draft-model output equals plain output ({}/{} accepted)",
            b.stats.accepted_tokens, b.stats.drafted_tokens
        );
    }
}

fn key(t: &[i32]) -> i32 {
    let mut k = 0i32;
    for &x in t {
        k = k.wrapping_mul(61).wrapping_add(x);
    }
    k
}

fn total_variation(a: &HashMap<i32, i32>, b: &HashMap<i32, i32>, runs: usize) -> f64 {
    let mut keys: HashSet<i32> = a.keys().copied().collect();
    keys.extend(b.keys().copied());
    let mut tv = 0f64;
    for k in keys {
        tv += (f64::from(*a.get(&k).unwrap_or(&0)) - f64::from(*b.get(&k).unwrap_or(&0))).abs() / runs as f64;
    }
    tv / 2.0
}

/// `DraftSpecTest` (the misleading-draft and self-draft cases) on the fake backend: greedy output equals plain output,
/// and the misleading draft gets rejections.
#[test]
fn draft_speculation_misleading_and_self_draft_equal_plain() {
    let prompts = [
        vec![5, 6, 7, 8, 5, 6, 7, 8, 5, 6],
        vec![12, 13, 12, 13, 12, 13, 14, 12, 13],
        vec![20, 9, 2, 33, 4, 4, 4, 4],
    ];
    let cfg = SpeculatorConfig::new(SpeculatorMode::Draft, 4, 8, 3, 0).unwrap();
    let g40 = greedy(40);
    // (b) a misleading draft: its best token is hidden every third position, so the target rejects drafts and both caches
    // continue from the accepted prefix
    let opts = SpeculatorOptions { adaptive_ngram: true, adaptive_draft: false, debug: false };
    for (i, pr) in prompts.iter().enumerate() {
        let plain = generate(&fake_engine(FakeModel::new(true), None), pr, &g40).tokens;
        let dm = DraftModel::new(Backend::new(FakeModel::misleading_hide()).unwrap(), VOCAB, None);
        let spec = fake_engine(FakeModel::new(true), Some((cfg, Some(dm), opts)));
        let r = generate(&spec, pr, &g40);
        assert_eq!(
            r.tokens, plain,
            "misleading draft, prompt {i}: output equals plain greedy ({} tokens, {} of {} drafts accepted)",
            r.tokens.len(),
            r.stats.accepted_tokens,
            r.stats.drafted_tokens
        );
        assert!(r.stats.drafted_tokens > r.stats.accepted_tokens, "  some drafts were rejected");
    }
    // (a) a correct self draft: every draft is accepted and output equals plain greedy
    for (i, pr) in prompts.iter().enumerate() {
        let plain = generate(&fake_engine(FakeModel::new(true), None), pr, &g40).tokens;
        let dm = DraftModel::new(Backend::new(FakeModel::new(true)).unwrap(), VOCAB, None);
        let spec = fake_engine(FakeModel::new(true), Some((cfg, Some(dm), SpeculatorOptions::default())));
        let r = generate(&spec, pr, &g40);
        assert_eq!(
            r.tokens, plain,
            "self draft, prompt {i}: output equals plain greedy ({} tokens, {} of {} drafts accepted)",
            r.tokens.len(),
            r.stats.accepted_tokens,
            r.stats.drafted_tokens
        );
        assert!(r.stats.drafted_tokens > 0, "self draft proposed tokens");
    }
}

#[test]
fn draft_spec_on_real_model_requires_c6b() {
    common::skip("DraftSpecTest on Qwen3-0.6B needs the C6b CPU backend with deterministic multi-token verification (not yet present)");
}

/// Java `GgufQwenNextTest`'s MTP support check: a backend without a head refuses the MTP mode.
#[test]
fn mtp_mode_needs_a_head_and_a_rollback_capability() {
    let backend = Backend::new(FakeModel::new(true)).unwrap();
    let e = Engine::builder(backend, mock::tokenizer(), &fake_core(), &[39]).build().unwrap();
    let cfg = SpeculatorConfig::new(SpeculatorMode::Mtp, 1, 4, 1, 0).unwrap();
    assert!(!e.enable_speculation(cfg, None).unwrap());
}

/// `DraftModel`'s pipelined path (`jllm.engine.draftPipeline`) proposes the same tokens as the plain path on the mock pipe.
#[test]
fn draft_model_pipeline_and_plain_paths_propose_the_same_tokens() {
    let hist: Vec<i32> = (0..12).map(|i| 2 + (i * 7) % 26).collect();
    let stopp: HashSet<i32> = HashSet::new();
    let mut plain_model = mock::MockModel::new(mock::Mode::Hash);
    plain_model.pipe = false;
    let plain_model = Arc::new(plain_model);
    let mut pipe_model = mock::MockModel::new(mock::Mode::Hash);
    pipe_model.pipe = true;
    let pipe_model = Arc::new(pipe_model);
    let mut plain = DraftModel::new_with_pipeline(Backend::new(plain_model.clone()).unwrap(), mock::VOCAB, None, false);
    let mut piped = DraftModel::new_with_pipeline(Backend::new(pipe_model.clone()).unwrap(), mock::VOCAB, None, true);
    let mut o1 = [0i32; 5];
    let mut o2 = [0i32; 5];
    let n1 = plain.propose(&hist, hist.len(), 5, &mut o1, mock::VOCAB, &stopp).unwrap();
    let n2 = piped.propose(&hist, hist.len(), 5, &mut o2, mock::VOCAB, &stopp).unwrap();
    assert_eq!(n1, n2);
    assert_eq!(o1[..n1], o2[..n2], "the pipelined draft model proposes what the plain path proposes");
    assert!(n1 > 0);
    assert!(pipe_model.calls().iter().any(|c| c.kind == "pipe"), "the pipelined path used the GreedyPipe");
    assert!(plain_model.calls().iter().all(|c| c.kind != "pipe"));
}

#[derive(Clone)]
struct AllowOnly(Vec<i32>);

impl TokenConstraint for AllowOnly {
    fn allows(&mut self, token: i32) -> bool {
        self.0.contains(&token)
    }
    fn accept(&mut self, token: i32) -> jllm_base::Result<()> {
        if self.allows(token) {
            Ok(())
        } else {
            Err(jllm_base::Error::invalid("token not allowed"))
        }
    }
    fn can_end(&self) -> bool {
        false
    }
    fn must_end(&self) -> bool {
        false
    }
    fn copy(&self) -> Option<Box<dyn TokenConstraint>> {
        Some(Box::new(self.clone()))
    }
}

/// `Speculator` cuts a draft at its first token the constraint refuses and verifies each row with the sampler's
/// constrained rule: greedy output equals the non-speculative constrained output.
#[test]
fn speculation_under_a_constraint_gives_the_plain_constrained_tokens() {
    let run_with = |spec: bool| -> (Vec<i32>, usize) {
        let model = Arc::new(mock::MockModel::new(mock::Mode::Script(vec![2])));
        let e = mock::engine(&model);
        let cfg = SpeculatorConfig::new(SpeculatorMode::Ngram, 6, 3, 1, 0).unwrap();
        if spec {
            let opts = SpeculatorOptions { adaptive_ngram: false, adaptive_draft: false, debug: false };
            assert!(e.enable_speculation_with(cfg, None, opts).unwrap());
        }
        let factory: ConstraintFactory = Arc::new(|| Box::new(AllowOnly(vec![2])));
        let d = Decoding::none().with_constraint(Some(factory));
        let prompt = vec![2i32; 40];
        let p = greedy(20);
        let r = e.generate_choices(&prompt, &p, &d, 1, None, mock::NEVER).unwrap().remove(0);
        (r.tokens, r.stats.drafted_tokens)
    };
    let (plain, _) = run_with(false);
    let (spec, drafted) = run_with(true);
    assert_eq!(spec, plain, "greedy constrained output with speculation equals plain");
    assert!(drafted > 0, "drafts were proposed and cut to the allowed token");
}

// Keep TokenConstraint referenced for the trait-object signature used by the seam.
#[allow(dead_code)]
fn _constraint(_: Option<&mut dyn TokenConstraint>) {}

