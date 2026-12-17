//! Port of `model/MtpFeeder.java`: the bookkeeping of a multi-token-prediction head (`Qwen3NextMtp`) that follows a
//! backend's forward passes: which rows of the head have been computed, with which hidden state and token, so that the
//! head's own KV cache holds, for every position `t` already passed, the row `(h_t, x_{t+1})` (the main model's final
//! hidden state after `x_t` and the token that followed) and nothing else.
//!
//! A pass that feeds tokens `x_pos .. x_{pos+n-1}` yields the hidden states `h_pos .. h_{pos+n-1}`. The pairs it
//! completes are `(h_t, x_{t+1})` for `t = pos .. pos+n-2`, and `(h_{pos-1}, x_pos)` for the position before it, whose
//! hidden state was *pending* since the previous pass (the last position's token is only known after sampling).
//! [`MtpFeeder::after_pass`] runs those rows; the last hidden state becomes the new pending one. A draft
//! ([`MtpFeeder::draft`]) runs the pending row early, with the token just sampled, and returns the head's logits; the
//! next pass then skips that row.
//!
//! In Java the feeder holds the backend's `Head` callback. In Rust the head is the backend's own slot, so owning it
//! would be a self-reference: every method that runs rows takes the head as `&mut dyn Head` argument instead.
#![forbid(unsafe_code)]

/// What the backend does for the head: a batch of rows at consecutive positions.
pub trait Head {
    /// Runs the head on `n` rows: row `i` is the main model's normed hidden state `hidden[i * dim ..]` and the token that
    /// followed it `tokens[i]`, at position `pos + i`; writes the head's K/V for them. `logits`: `None`, or the buffer
    /// that receives the head's logits of the *last* row.
    fn rows(&mut self, tokens: &[u32], hidden: &[f32], n: usize, pos: usize, logits: Option<&mut [f32]>) -> jllm_base::Result<()>;
}

#[derive(Debug)]
pub struct MtpFeeder {
    dim: usize,
    enabled: bool,
    valid: bool,
    pending: Vec<f32>,
    /// -1 = none yet (Java's int).
    pending_pos: i64,
    /// The pending position's row was run with this token already (a draft).
    done_token: i64,
    rows_h: Vec<f32>,
    rows_t: Vec<u32>,
    saved_pending: Vec<f32>,
    saved_pending_pos: i64,
    saved_done_token: i64,
    saved_valid: bool,
}

impl MtpFeeder {
    pub fn new(dim: usize) -> MtpFeeder {
        MtpFeeder {
            dim,
            enabled: false,
            valid: false,
            pending: vec![0.0; dim],
            pending_pos: -1,
            done_token: -1,
            rows_h: Vec::new(),
            rows_t: Vec::new(),
            saved_pending: vec![0.0; dim],
            saved_pending_pos: 0,
            saved_done_token: 0,
            saved_valid: false,
        }
    }

    pub fn enable(&mut self, on: bool) {
        self.enabled = on;
        if !on {
            self.valid = false;
        }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// True when the head holds every row up to the last pass and a draft can be asked for.
    pub fn ready(&self, state_pos: usize) -> bool {
        self.enabled && self.valid && self.pending_pos >= 0 && self.pending_pos == state_pos as i64 - 1
    }

    /// The head's K/V no longer match the main state (it was loaded or copied): drafts are off until a prompt starts again.
    pub fn invalidate(&mut self) {
        self.valid = false;
    }

    /// Called after a main pass of `n` tokens `tokens[..n]` at `pos` with their normed hidden states `hidden[.. n * dim]`.
    pub fn after_pass(&mut self, head: &mut dyn Head, tokens: &[u32], n: usize, pos: usize, hidden: &[f32]) -> jllm_base::Result<()> {
        if !self.enabled {
            return Ok(());
        }
        let dim = self.dim;
        if pos == 0 {
            self.valid = true;
            self.pending_pos = -1;
            self.done_token = -1;
        } else if !self.valid || self.pending_pos != pos as i64 - 1 {
            self.valid = false;
            return Ok(());
        }
        let with_pending = pos > 0 && self.done_token != i64::from(tokens[0]);
        let rows = usize::from(with_pending) + n - 1;
        if rows > 0 {
            if self.rows_h.len() < rows * dim {
                self.rows_h = vec![0.0; rows * dim];
                self.rows_t = vec![0; rows];
            }
            let mut r = 0;
            if with_pending {
                self.rows_h[..dim].copy_from_slice(&self.pending);
                self.rows_t[r] = tokens[0];
                r += 1;
            }
            for i in 0..n - 1 {
                self.rows_h[r * dim..(r + 1) * dim].copy_from_slice(&hidden[i * dim..(i + 1) * dim]);
                self.rows_t[r] = tokens[1 + i];
                r += 1;
            }
            head.rows(&self.rows_t[..rows], &self.rows_h[..rows * dim], rows, if with_pending { pos - 1 } else { pos }, None)?;
        }
        self.pending.copy_from_slice(&hidden[(n - 1) * dim..n * dim]);
        self.pending_pos = (pos + n - 1) as i64;
        self.done_token = -1;
        Ok(())
    }

    /// Runs the head's pending row with `token` (the token just sampled after the last processed position) and returns,
    /// in `logits`, its guess for the token after it.
    pub fn draft(&mut self, head: &mut dyn Head, token: u32, logits: &mut [f32]) -> jllm_base::Result<()> {
        head.rows(&[token], &self.pending, 1, self.pending_pos as usize, Some(logits))?;
        self.done_token = i64::from(token);
        Ok(())
    }

    /// After a pass of which only the first `kept` tokens count (the rest was a rejected draft): the last kept position's
    /// hidden state is the pending one again, as if the pass had been that short. The head's rows computed for positions
    /// past it are overwritten by the next pass.
    pub fn truncate(&mut self, pos: usize, kept: usize, hidden: &[f32]) {
        let dim = self.dim;
        self.pending.copy_from_slice(&hidden[(kept - 1) * dim..kept * dim]);
        self.pending_pos = (pos + kept - 1) as i64;
        self.done_token = -1;
    }

    /// Remembers the pending hidden state (before a verification pass that may be rolled back).
    pub fn snapshot(&mut self) {
        self.saved_pending.copy_from_slice(&self.pending);
        self.saved_pending_pos = self.pending_pos;
        self.saved_done_token = self.done_token;
        self.saved_valid = self.valid;
    }

    pub fn restore(&mut self) {
        self.pending.copy_from_slice(&self.saved_pending);
        self.pending_pos = self.saved_pending_pos;
        self.done_token = self.saved_done_token;
        self.valid = self.saved_valid;
    }

    /// For tests: the tokens of the rows of the latest `head.rows` call (Java's package-private `rowTokens()`).
    pub fn row_tokens(&self) -> &[u32] {
        &self.rows_t
    }
}

impl std::fmt::Display for MtpFeeder {
    /// `mtp(enabled=true valid=true pending@4 done=-1)`
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "mtp(enabled={} valid={} pending@{} done={})", self.enabled, self.valid, self.pending_pos, self.done_token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Records every call of the head.
    #[derive(Default)]
    struct Rec {
        calls: Vec<(Vec<u32>, Vec<f32>, usize, bool)>,
    }

    impl Head for Rec {
        fn rows(&mut self, tokens: &[u32], hidden: &[f32], n: usize, pos: usize, logits: Option<&mut [f32]>) -> jllm_base::Result<()> {
            assert_eq!(tokens.len(), n);
            let has = logits.is_some();
            if let Some(l) = logits {
                l[0] = 42.0;
            }
            self.calls.push((tokens.to_vec(), hidden.to_vec(), pos, has));
            Ok(())
        }
    }

    fn hidden(n: usize, base: f32) -> Vec<f32> {
        (0..n * 2).map(|i| base + i as f32).collect()
    }

    #[test]
    fn rows_pair_each_state_with_the_next_token() {
        let (mut f, mut h) = (MtpFeeder::new(2), Rec::default());
        f.enable(true);
        // prompt of 3 tokens: rows (h0, x1), (h1, x2) at positions 0, 1; h2 is pending
        f.after_pass(&mut h, &[10, 11, 12], 3, 0, &hidden(3, 0.0)).unwrap();
        assert_eq!(h.calls.len(), 1);
        assert_eq!((&h.calls[0].0[..], h.calls[0].2), (&[11u32, 12][..], 0));
        assert_eq!(h.calls[0].1, vec![0.0, 1.0, 2.0, 3.0]);
        assert!(f.ready(3) && !f.ready(4));
        // decode of token 13 at position 3: the pending row (h2, x3 = 13) at position 2, nothing else
        f.after_pass(&mut h, &[13], 1, 3, &hidden(1, 100.0)).unwrap();
        assert_eq!((&h.calls[1].0[..], h.calls[1].2), (&[13u32][..], 2));
        assert_eq!(h.calls[1].1, vec![4.0, 5.0]);
        assert!(f.ready(4));
        assert_eq!(f.to_string(), "mtp(enabled=true valid=true pending@3 done=-1)");
    }

    #[test]
    fn a_draft_runs_the_pending_row_early_and_the_next_pass_skips_it() {
        let (mut f, mut h) = (MtpFeeder::new(2), Rec::default());
        f.enable(true);
        f.after_pass(&mut h, &[10], 1, 0, &hidden(1, 0.0)).unwrap();
        assert!(h.calls.is_empty()); // a single token completes no pair
        let mut logits = [0f32; 3];
        f.draft(&mut h, 11, &mut logits).unwrap();
        assert_eq!(logits[0], 42.0);
        assert_eq!((h.calls[0].0.clone(), h.calls[0].2, h.calls[0].3), (vec![11], 0, true));
        // the pass that feeds the token the draft used: no pending row, no rows for one token
        f.after_pass(&mut h, &[11], 1, 1, &hidden(1, 7.0)).unwrap();
        assert_eq!(h.calls.len(), 1);
    }

    #[test]
    fn snapshot_restore_and_truncate() {
        let (mut f, mut h) = (MtpFeeder::new(2), Rec::default());
        f.enable(true);
        f.after_pass(&mut h, &[10], 1, 0, &hidden(1, 0.0)).unwrap();
        f.snapshot();
        f.after_pass(&mut h, &[11, 12], 2, 1, &hidden(2, 50.0)).unwrap(); // a verification pass of two tokens
        assert!(f.ready(3));
        f.restore();
        assert!(f.ready(1));
        f.after_pass(&mut h, &[11, 12], 2, 1, &hidden(2, 50.0)).unwrap();
        f.truncate(1, 1, &hidden(2, 50.0)); // the draft was rejected: only the first token counts
        assert!(f.ready(2));
    }

    #[test]
    fn a_gap_invalidates_and_a_new_prompt_revalidates() {
        let (mut f, mut h) = (MtpFeeder::new(2), Rec::default());
        f.enable(true);
        f.after_pass(&mut h, &[1, 2], 2, 0, &hidden(2, 0.0)).unwrap();
        f.after_pass(&mut h, &[3], 1, 5, &hidden(1, 0.0)).unwrap(); // not the next position
        assert!(!f.ready(6));
        f.after_pass(&mut h, &[1], 1, 0, &hidden(1, 0.0)).unwrap();
        assert!(f.ready(1));
        f.enable(false);
        assert!(!f.ready(1));
    }
}
