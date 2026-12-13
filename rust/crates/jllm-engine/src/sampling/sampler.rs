//! Port of `sampling/Sampler.java`.
//!
//! Token sampler: penalties, logit bias, temperature, top-k, top-p (nucleus), min-p, then a categorical draw. One
//! instance per generation request (it tracks token counts for the penalties).
//!
//! The arithmetic is Java's on purpose: `float` operations stay `f32`, the sums and the cumulative probabilities
//! are `f64`, `exp` is computed in `f64` and rounded to `f32` (`(float) Math.exp(x)`), and the random numbers come
//! from [`SplittableRandom`], so the same seed and logits choose the same tokens as the Java engine (checked
//! against Java 21 in `tests/sampling_java.rs`). `Math.exp` itself is the one place that can differ in the last
//! bit between platforms (HotSpot's intrinsic vs the C library's); after the rounding to `f32` that changes a
//! weight only for an argument within 2^-29 of a rounding boundary.

use super::constraint::TokenConstraint;
use super::params::SamplingParams;
use super::rng::SplittableRandom;
use std::cmp::Ordering;

/// How many of the most likely tokens a constrained step considers (and checks) before widening its search.
pub const CONSTRAINED_POOL: usize = 256;

/// `Math.max(float, float)`: NaN wins, and `+0.0` is larger than `-0.0`.
fn jmax(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return a;
    }
    if b.is_nan() {
        return b;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() { b } else { a };
    }
    if a >= b { a } else { b }
}

/// `Float.compare`: a total order with `-0.0 < 0.0` and NaN above everything.
fn float_compare(a: f32, b: f32) -> Ordering {
    if a < b {
        Ordering::Less
    } else if a > b {
        Ordering::Greater
    } else {
        let bits = |x: f32| if x.is_nan() { 0x7fc0_0000u32 as i32 } else { x.to_bits() as i32 };
        bits(a).cmp(&bits(b))
    }
}

/// What decides whether a token may be chosen: a plain predicate, or a constraint (end-of-sequence tokens are
/// allowed exactly when the constrained output may end).
enum Allowed<'a> {
    Pred(&'a mut dyn FnMut(i32) -> bool),
    Con { c: &'a mut dyn TokenConstraint, is_stop: &'a dyn Fn(i32) -> bool, lists: bool },
}

impl Allowed<'_> {
    fn test(&mut self, id: i32) -> bool {
        match self {
            Allowed::Pred(f) => f(id),
            Allowed::Con { c, is_stop, .. } => {
                if is_stop(id) { c.can_end() } else { c.allows(id) }
            }
        }
    }
}

/// Token sampler (see the module docs).
pub struct Sampler {
    p: SamplingParams,
    vocab: usize,
    rng: SplittableRandom,
    seen: Vec<bool>,
    generated_counts: Vec<i32>,
    bias: Option<Vec<f32>>, // OpenAI logit_bias, added to the logits after the penalties
    // scratch
    idx: Vec<i32>,
    val: Vec<f32>,
    /// Full-vocabulary softmax denominator computed by the last `nucleus_candidates` call.
    nucleus_sum: f64,
    c_idx: Vec<i32>,
    c_val: Vec<f32>,
    /// Candidate count and total weight of the distribution `build` made.
    keep: usize,
    total: f64,
}

impl Sampler {
    /// `vocab`: number of valid token ids; logits beyond it (padding rows of the embedding) are never sampled.
    /// `bias`: added to the logits before sampling (after the penalties), indexed by token id; OpenAI's
    /// `logit_bias`: -100 effectively bans a token, +100 all but forces it.
    pub fn new(p: SamplingParams, vocab: usize, prompt: &[i32], bias: Option<Vec<f32>>) -> Sampler {
        let rng = if p.seed >= 0 { SplittableRandom::new(p.seed) } else { SplittableRandom::from_entropy() };
        let mut seen = vec![false; vocab];
        for &t in prompt {
            if t >= 0 && (t as usize) < vocab {
                seen[t as usize] = true;
            }
        }
        let cap = if p.top_k > 0 { (p.top_k as usize).min(vocab) } else { vocab };
        Sampler {
            p,
            vocab,
            rng,
            seen,
            generated_counts: vec![0; vocab],
            bias,
            idx: vec![0; cap],
            val: vec![0.0; cap],
            nucleus_sum: 0.0,
            c_idx: Vec::new(),
            c_val: Vec::new(),
            keep: 0,
            total: 0.0,
        }
    }

    /// Records a generated token so the penalties see it.
    pub fn accept(&mut self, token: i32) {
        if token >= 0 && (token as usize) < self.vocab {
            self.seen[token as usize] = true;
            self.generated_counts[token as usize] += 1;
        }
    }

    /// Greedy without penalties: the next token is exactly the argmax of the logits (lowest index among equal
    /// maxima), which a device can compute itself (pipelined decoding).
    pub fn greedy_plain(&self) -> bool {
        (self.p.temperature == 0.0 || self.p.top_k == 1)
            && self.p.repetition_penalty == 1.0
            && self.p.presence_penalty == 0.0
            && self.p.frequency_penalty == 0.0
            && self.bias.is_none()
    }

    /// The candidates and weights `build` made by the last sample / verify (the unnormalized distribution the draw
    /// used: token ids, `f32` weights, and the total weight); for tests and diagnostics.
    pub fn distribution(&self) -> (&[i32], &[f32], f64) {
        (&self.idx[..self.keep], &self.val[..self.keep], self.total)
    }

    /// Samples the next token. `logits` is modified in place.
    pub fn sample(&mut self, logits: &mut [f32]) -> i32 {
        if !self.prepare(logits) {
            return self.argmax(logits);
        }
        self.draw(logits)
    }

    /// Samples the next token among those `allowed` accepts (constrained decoding), or returns -1 when none is.
    /// Greedy first tests the argmax: when the model's own choice is allowed (most steps) that is the answer and
    /// nothing else is checked. Otherwise the constraint is checked lazily: the [`CONSTRAINED_POOL`] most likely
    /// tokens (after penalties and bias) are tested, most likely first; only if none of them is allowed is the
    /// whole vocabulary scanned. Greedy takes the first allowed token. Sampling draws from the allowed tokens among
    /// those candidates, renormalized: top-k keeps the k most likely allowed tokens, top-p and min-p apply to the
    /// renormalized distribution, so the tail beyond the candidates (negligible next to them) is left out.
    /// `logits` is modified in place.
    pub fn sample_masked(&mut self, logits: &mut [f32], allowed: &mut dyn FnMut(i32) -> bool) -> i32 {
        self.apply_penalties(logits);
        self.masked(logits, &mut Allowed::Pred(allowed), -1)
    }

    /// [`verify`](Self::verify) under a predicate: the result is distributed like
    /// [`sample_masked`](Self::sample_masked) and equals `draft` (an allowed token) exactly when the draft is
    /// accepted. Greedy: the masked argmax, whatever the draft.
    pub fn verify_masked(&mut self, logits: &mut [f32], draft: i32, allowed: &mut dyn FnMut(i32) -> bool) -> i32 {
        self.apply_penalties(logits);
        self.masked(logits, &mut Allowed::Pred(allowed), draft)
    }

    /// Sampling where nearly everything is allowed (`TokenConstraint::relaxed`, free text between tool calls): a
    /// plain sample, kept when `allowed` accepts it; otherwise a masked sample. The result is distributed exactly
    /// as the plain distribution restricted to the allowed tokens whenever the masked fallback covers them
    /// (p(x) + (1 - A) p(x) / A = p(x) / A for an allowed x, A the allowed mass), and free text is the
    /// unconstrained text token for token.
    pub fn sample_relaxed(&mut self, logits: &mut [f32], allowed: &mut dyn FnMut(i32) -> bool) -> i32 {
        self.apply_penalties(logits);
        self.relaxed_pick(logits, &mut Allowed::Pred(allowed))
    }

    fn relaxed_pick(&mut self, logits: &[f32], allowed: &mut Allowed) -> i32 {
        let t = if self.build(logits) { self.draw(logits) } else { self.argmax(logits) };
        if allowed.test(t) { t } else { self.masked(logits, allowed, -1) }
    }

    /// [`verify`](Self::verify) where nearly everything is allowed; the fallback as in
    /// [`sample_relaxed`](Self::sample_relaxed).
    pub fn verify_relaxed(&mut self, logits: &mut [f32], draft: i32, allowed: &mut dyn FnMut(i32) -> bool) -> i32 {
        self.apply_penalties(logits);
        self.relaxed_verify(logits, draft, &mut Allowed::Pred(allowed))
    }

    fn relaxed_verify(&mut self, logits: &[f32], draft: i32, allowed: &mut Allowed) -> i32 {
        let mut t;
        if !self.build(logits) {
            t = self.argmax(logits);
        } else {
            t = -1;
            let mut i = 0;
            while i < self.keep && t < 0 {
                if self.idx[i] == draft {
                    if self.val[i] > 0.0 && self.rng.next_double() * self.total < f64::from(self.val[i]) {
                        t = draft;
                    } else {
                        self.total -= f64::from(self.val[i]);
                        self.val[i] = 0.0;
                    }
                    break;
                }
                i += 1;
            }
            if t < 0 {
                t = self.draw(logits);
            }
        }
        if allowed.test(t) { t } else { self.masked(logits, allowed, -1) }
    }

    /// The next token under `c` (Java: `c == null` means unconstrained, which is [`sample`](Self::sample) here): an
    /// end-of-sequence token (`is_stop`) is allowed exactly when the constrained output may end. Relaxed states
    /// sample as [`sample_relaxed`](Self::sample_relaxed). Returns the token, or -1 when the constraint allows none.
    pub fn sample_constrained(&mut self, logits: &mut [f32], c: &mut dyn TokenConstraint, is_stop: &dyn Fn(i32) -> bool) -> i32 {
        if c.relaxed() {
            self.apply_penalties(logits);
            return self.relaxed_pick(logits, &mut Allowed::Con { c, is_stop, lists: false });
        }
        self.apply_penalties(logits);
        self.masked(logits, &mut Allowed::Con { c, is_stop, lists: true }, -1)
    }

    /// [`verify`](Self::verify) under `c`, like [`sample_constrained`](Self::sample_constrained) (unconstrained is
    /// [`verify`](Self::verify)).
    pub fn verify_constrained(
        &mut self,
        logits: &mut [f32],
        draft: i32,
        c: &mut dyn TokenConstraint,
        is_stop: &dyn Fn(i32) -> bool,
    ) -> i32 {
        if c.relaxed() {
            self.apply_penalties(logits);
            return self.relaxed_verify(logits, draft, &mut Allowed::Con { c, is_stop, lists: false });
        }
        self.apply_penalties(logits);
        self.masked(logits, &mut Allowed::Con { c, is_stop, lists: true }, draft)
    }

    /// The masked choice (penalties already applied): candidates, then greedy pick or a draw; with `draft >= 0` the
    /// speculative accept / resample rule over the masked distribution. A constraint with lists enabled and an
    /// output that may not end here supplies its `allowed_tokens` as the candidates, instead of the allowed tokens
    /// among the most likely of the whole vocabulary.
    fn masked(&mut self, logits: &[f32], allowed: &mut Allowed, draft: i32) -> i32 {
        let greedy = self.p.temperature == 0.0 || self.p.top_k == 1;
        if greedy {
            let a = self.argmax(logits);
            if allowed.test(a) {
                return a;
            }
        }
        let want = if greedy {
            1
        } else if self.p.top_k > 0 {
            (self.p.top_k as usize).min(CONSTRAINED_POOL)
        } else {
            CONSTRAINED_POOL
        };
        let pool = self.vocab.min(CONSTRAINED_POOL);
        if self.c_idx.is_empty() {
            self.c_idx = vec![0; pool];
            self.c_val = vec![0.0; pool];
        }
        // (the list leaves out end-of-sequence tokens)
        let listed = match allowed {
            Allowed::Con { c, lists: true, .. } => !c.can_end(),
            _ => false,
        };
        let mut list = if listed { Self::list_of(allowed, false) } else { None };
        let n;
        if let Some(l) = &list {
            // the whole allowed set is known and small: no pass over the vocabulary
            n = Self::top_of(l, logits, want, self.vocab, &mut self.c_idx, &mut self.c_val);
        } else {
            let mut k = 0;
            let m = top_k(logits, self.vocab, pool, &mut self.c_idx, &mut self.c_val, None);
            let mut i = 0;
            while i < m && k < want {
                if allowed.test(self.c_idx[i]) {
                    self.c_idx[k] = self.c_idx[i];
                    self.c_val[k] = self.c_val[i];
                    k += 1;
                }
                i += 1;
            }
            if k == 0 && m < self.vocab {
                // nothing likely is allowed: the allowed set, or else a search of everything
                list = if listed { Self::list_of(allowed, true) } else { None };
                k = match &list {
                    Some(l) => Self::top_of(l, logits, want, self.vocab, &mut self.c_idx, &mut self.c_val),
                    None => top_k(logits, self.vocab, want, &mut self.c_idx, &mut self.c_val, Some(allowed)),
                };
            }
            n = k;
        }
        if n == 0 {
            return -1;
        }
        if greedy || n == 1 {
            return self.c_idx[0];
        }
        let inv_t = 1f32 / self.p.temperature;
        let mut sum = 0f64;
        for i in 0..n {
            let e = (f64::from((self.c_val[i] - self.c_val[0]) * inv_t).exp()) as f32;
            self.c_val[i] = e;
            sum += f64::from(e);
        }
        let mut kept = n;
        if self.p.top_p < 1.0 {
            let mut cum = 0f64;
            for i in 0..n {
                cum += f64::from(self.c_val[i]) / sum;
                if cum >= f64::from(self.p.top_p) {
                    kept = i + 1;
                    break;
                }
            }
        }
        let mut t = 0f64;
        for i in 0..kept {
            if self.c_val[i] < self.p.min_p {
                // relative to the most likely allowed token (weight 1)
                self.c_val[i] = 0.0;
            }
            t += f64::from(self.c_val[i]);
        }
        if draft >= 0 {
            for i in 0..kept {
                if self.c_idx[i] == draft {
                    if self.c_val[i] > 0.0 && self.rng.next_double() * t < f64::from(self.c_val[i]) {
                        return draft;
                    }
                    t -= f64::from(self.c_val[i]);
                    self.c_val[i] = 0.0;
                    break;
                }
            }
        }
        let r = self.rng.next_double() * t;
        let mut acc = 0f64;
        for i in 0..kept {
            acc += f64::from(self.c_val[i]);
            if r < acc {
                return self.c_idx[i];
            }
        }
        for i in 0..kept {
            // rounding: the last token with weight
            if self.c_val[kept - 1 - i] > 0.0 {
                return self.c_idx[kept - 1 - i];
            }
        }
        self.c_idx[0]
    }

    fn list_of(allowed: &mut Allowed, compute: bool) -> Option<std::sync::Arc<[i32]>> {
        match allowed {
            Allowed::Con { c, .. } => c.allowed_tokens(compute),
            Allowed::Pred(_) => None,
        }
    }

    /// The `want` most likely of `list` into `ix` / `v`, sorted descending; returns how many.
    fn top_of(list: &[i32], logits: &[f32], want: usize, vocab: usize, ix: &mut [i32], v: &mut [f32]) -> usize {
        let mut n = 0;
        for &id in list {
            if id as usize >= vocab {
                continue;
            }
            let x = logits[id as usize];
            if n < want {
                v[n] = x;
                ix[n] = id;
                sift_up(ix, v, n);
                n += 1;
            } else if x > v[0] {
                v[0] = x;
                ix[0] = id;
                sift_down(ix, v, 0, n);
            }
        }
        for end in (1..n).rev() {
            swap(ix, v, 0, end);
            sift_down(ix, v, 0, end);
        }
        n
    }

    /// Speculative-sampling step for a deterministic draft token (a prompt-lookup match or a greedy draft model: its
    /// proposal distribution is one-hot, q(draft) = 1). Greedy: returns the target's argmax, which equals `draft`
    /// exactly when the draft is right. Sampling: accepts `draft` with probability min(1, p(draft) / q(draft)) =
    /// p(draft), where p is the distribution [`sample`](Self::sample) would draw from (penalties, temperature,
    /// top-k, top-p, min-p applied); otherwise draws from norm(max(0, p - q)), i.e. p with the draft's mass
    /// removed. The returned token is then distributed exactly as a plain sample would be, and it equals `draft` iff
    /// the draft was accepted. `logits` is modified in place.
    pub fn verify(&mut self, logits: &mut [f32], draft: i32) -> i32 {
        if !self.prepare(logits) {
            return self.argmax(logits);
        }
        for i in 0..self.keep {
            if self.idx[i] == draft {
                if self.val[i] > 0.0 && self.rng.next_double() * self.total < f64::from(self.val[i]) {
                    return draft;
                }
                self.total -= f64::from(self.val[i]);
                self.val[i] = 0.0;
                break;
            }
        }
        self.draw(logits)
    }

    /// Applies the penalties and builds the sampling distribution into `idx` / `val` (weights, not yet normalized;
    /// `keep` candidates, `total` their sum). Returns false when decoding is greedy (the distribution is the argmax).
    fn prepare(&mut self, logits: &mut [f32]) -> bool {
        self.apply_penalties(logits);
        self.build(logits)
    }

    /// `prepare` without the penalties (already applied).
    fn build(&mut self, logits: &[f32]) -> bool {
        if self.p.temperature == 0.0 || self.p.top_k == 1 {
            return false;
        }
        let inv_t = 1f32 / self.p.temperature;
        let n;
        let mut sorted = true;
        let mut nucleus = false;
        if self.p.top_k > 0 && (self.p.top_k as usize) < self.vocab {
            n = top_k(logits, self.vocab, self.p.top_k as usize, &mut self.idx, &mut self.val, None);
        } else if self.p.top_p < 1.0 {
            n = self.nucleus_candidates(logits, inv_t);
            nucleus = true;
        } else {
            // plain temperature sampling over the whole vocabulary, no need to sort
            n = self.vocab;
            for i in 0..n {
                self.idx[i] = i as i32;
                self.val[i] = logits[i];
            }
            sorted = false;
        }
        // softmax over candidates
        let mut max = f32::NEG_INFINITY;
        for i in 0..n {
            max = jmax(max, self.val[i]);
        }
        let mut sum = 0f64;
        for i in 0..n {
            let e = (f64::from((self.val[i] - max) * inv_t).exp()) as f32;
            self.val[i] = e;
            sum += f64::from(e);
        }
        if nucleus {
            // Top-p is defined over the whole distribution. The candidates are only the tokens that can be in the
            // nucleus; normalizing by their mass alone would inflate every cumulative probability and cut the
            // nucleus early. Whenever any candidate survives the bound the most likely token does too, so the max
            // used in nucleus_candidates() equals the one above and the two denominators are comparable.
            sum = self.nucleus_sum;
        }
        // top-p on the sorted candidates
        let mut kept = n;
        if sorted && self.p.top_p < 1.0 {
            let mut cum = 0f64;
            for i in 0..n {
                cum += f64::from(self.val[i]) / sum;
                if cum >= f64::from(self.p.top_p) {
                    kept = i + 1;
                    break;
                }
            }
        }
        // min-p relative to the most likely token (whose unnormalized weight is exp(0) = 1)
        if self.p.min_p > 0.0 {
            let threshold = self.p.min_p;
            for i in 0..kept {
                if self.val[i] < threshold {
                    self.val[i] = 0.0;
                }
            }
        }
        let mut t = 0f64;
        for i in 0..kept {
            t += f64::from(self.val[i]);
        }
        self.keep = kept;
        self.total = t;
        true
    }

    /// One categorical draw from the distribution `build` made.
    fn draw(&mut self, logits: &[f32]) -> i32 {
        let r = self.rng.next_double() * self.total;
        let mut acc = 0f64;
        for i in 0..self.keep {
            acc += f64::from(self.val[i]);
            if r < acc {
                return self.idx[i];
            }
        }
        self.argmax(logits)
    }

    fn apply_penalties(&self, logits: &mut [f32]) {
        let rep = self.p.repetition_penalty;
        let pres = self.p.presence_penalty;
        let freq = self.p.frequency_penalty;
        let any = rep != 1.0 || pres != 0.0 || freq != 0.0;
        if any {
            for t in 0..self.vocab {
                if !self.seen[t] {
                    continue;
                }
                if rep != 1.0 {
                    logits[t] = if logits[t] > 0.0 { logits[t] / rep } else { logits[t] * rep };
                }
                let cnt = self.generated_counts[t];
                if cnt > 0 {
                    logits[t] -= pres + freq * cnt as f32;
                }
            }
        }
        if let Some(bias) = &self.bias {
            for t in 0..self.vocab {
                logits[t] += bias[t];
            }
        }
    }

    fn argmax(&self, logits: &[f32]) -> i32 {
        let mut best = 0;
        for i in 1..self.vocab {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        best as i32
    }

    /// Without top-k, only tokens whose probability can matter for top-p are candidates: anything below
    /// (1 - topP) / (V - 1) can never be inside the nucleus. This avoids sorting the whole vocabulary.
    fn nucleus_candidates(&mut self, logits: &[f32], inv_t: f32) -> usize {
        let mut max = f32::NEG_INFINITY;
        for i in 0..self.vocab {
            max = jmax(max, logits[i]);
        }
        let mut sum = 0f64;
        for i in 0..self.vocab {
            sum += f64::from((logits[i] - max) * inv_t).exp();
        }
        self.nucleus_sum = sum;
        let cutoff = if self.p.top_p < 1.0 { (1.0 - f64::from(self.p.top_p)) / (self.vocab as f64 - 1.0) } else { 0.0 };
        let mut n = 0;
        for i in 0..self.vocab {
            if f64::from((logits[i] - max) * inv_t).exp() / sum >= cutoff {
                self.idx[n] = i as i32;
                self.val[n] = logits[i];
                n += 1;
            }
        }
        self.sort_descending(n);
        n
    }

    /// Stable sort of the first `n` candidates by logit, largest first (`Arrays.sort` of boxed indices with
    /// `Float.compare`, which is a stable merge sort).
    fn sort_descending(&mut self, n: usize) {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| float_compare(self.val[b], self.val[a]));
        let i2: Vec<i32> = order.iter().map(|&o| self.idx[o]).collect();
        let v2: Vec<f32> = order.iter().map(|&o| self.val[o]).collect();
        self.idx[..n].copy_from_slice(&i2);
        self.val[..n].copy_from_slice(&v2);
    }
}

/// Selects the `k` largest logits among the tokens `allowed` accepts (all when `None`) into `ix` / `v`, sorted
/// descending. Uses a size-k min-heap. Returns how many were selected.
fn top_k(
    logits: &[f32],
    vocab: usize,
    k: usize,
    ix: &mut [i32],
    v: &mut [f32],
    mut allowed: Option<&mut Allowed>,
) -> usize {
    let mut n = 0;
    for i in 0..vocab {
        let x = logits[i];
        if n < k {
            if let Some(a) = allowed.as_deref_mut() {
                if !a.test(i as i32) {
                    continue;
                }
            }
            v[n] = x;
            ix[n] = i as i32;
            sift_up(ix, v, n);
            n += 1;
        } else if x > v[0] && allowed.as_deref_mut().is_none_or(|a| a.test(i as i32)) {
            v[0] = x;
            ix[0] = i as i32;
            sift_down(ix, v, 0, n);
        }
    }
    // heap-sort ascending min-heap into descending order
    for end in (1..n).rev() {
        swap(ix, v, 0, end);
        sift_down(ix, v, 0, end);
    }
    n
}

fn sift_up(ix: &mut [i32], v: &mut [f32], mut i: usize) {
    while i > 0 {
        let parent = (i - 1) / 2;
        if v[i] >= v[parent] {
            return;
        }
        swap(ix, v, i, parent);
        i = parent;
    }
}

fn sift_down(ix: &mut [i32], v: &mut [f32], mut i: usize, n: usize) {
    loop {
        let l = 2 * i + 1;
        let r = l + 1;
        let mut m = i;
        if l < n && v[l] < v[m] {
            m = l;
        }
        if r < n && v[r] < v[m] {
            m = r;
        }
        if m == i {
            return;
        }
        swap(ix, v, i, m);
        i = m;
    }
}

fn swap(ix: &mut [i32], v: &mut [f32], a: usize, b: usize) {
    v.swap(a, b);
    ix.swap(a, b);
}
