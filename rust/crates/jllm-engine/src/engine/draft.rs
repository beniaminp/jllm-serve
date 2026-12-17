//! Port of `engine/DraftModel.java`: a small model of the same tokenizer that proposes tokens greedily.
//!
//! It has its own backend and KV cache; between calls it remembers which tokens that cache holds (`fed`) and re-feeds only
//! what differs from the new history (the tokens the target accepted or replaced since the last proposal). The cache is
//! "rolled back" by bookkeeping alone: positions are overwritten in place. On a backend with a [`GreedyPipe`] the draft's
//! decode steps are pipelined (the same order of submits and reads as Java; the pipe is created after the prefill because a
//! Rust pipe borrows the slot mutably).
//!
//! Java system properties: `jllm.engine.draftPipeline=false` becomes `JLLM_ENGINE_DRAFT_PIPELINE=false` (or
//! [`DraftModel::new_with_pipeline`]).
#![forbid(unsafe_code)]

use jllm_base::Result;
use jllm_model::backend::{Backend, GreedyPipe};
use std::collections::HashSet;

/// What a draft model releases when closed: its backend and an optional hook (Java `afterClose`).
pub struct DraftModel {
    inner: Option<DraftInner>,
    vocab_size: usize,
    logits: Vec<f32>,
    fed: Vec<i32>, // tokens whose K/V the backend holds, positions [0, fed_len)
    fed_len: usize,
    last_steps: usize,
    pipeline: bool,
    after_close: Option<Box<dyn FnOnce() + Send>>,
}

struct DraftInner {
    backend: Backend,
}

impl DraftModel {
    /// Java `new DraftModel(backend, vocabSize, afterClose)`; pipeline on unless the environment turns it off.
    pub fn new(backend: Backend, vocab_size: usize, after_close: Option<Box<dyn FnOnce() + Send>>) -> DraftModel {
        let pipeline = std::env::var("JLLM_ENGINE_DRAFT_PIPELINE")
            .map(|v| v != "false")
            .unwrap_or(true);
        DraftModel::new_with_pipeline(backend, vocab_size, after_close, pipeline)
    }

    /// Explicit pipeline switch (for tests and the `--setting` comparisons of Java).
    pub fn new_with_pipeline(backend: Backend, vocab_size: usize, after_close: Option<Box<dyn FnOnce() + Send>>, pipeline: bool) -> DraftModel {
        DraftModel {
            inner: Some(DraftInner { backend }),
            vocab_size,
            logits: vec![0.0; vocab_size],
            fed: vec![0; 256],
            fed_len: 0,
            last_steps: 0,
            pipeline,
            after_close,
        }
    }

    pub fn backend(&self) -> &Backend {
        &self.inner.as_ref().expect("the draft model is open").backend
    }

    pub fn backend_mut(&mut self) -> &mut Backend {
        &mut self.inner.as_mut().expect("the draft model is open").backend
    }

    /// Draft decode steps the last [`propose`](Self::propose) ran (the speculator divides its time by them).
    pub fn last_steps(&self) -> usize {
        self.last_steps
    }

    /// Greedily proposes up to `want` tokens that follow `hist[0..len)`, into `out`. Returns the number proposed (0 when
    /// the draft's context is full); a stop token ends the proposal. `stop_ids`: ids at or above `vocab` are never
    /// proposed, and an end-of-sequence token ends the proposal.
    pub fn propose(&mut self, hist: &[i32], len: usize, want: usize, out: &mut [i32], vocab: usize, stop_ids: &HashSet<i32>) -> Result<usize> {
        self.last_steps = 0;
        if len == 0 {
            return Ok(0);
        }
        // Disjoint borrows of the fields below are done through the inner backend where needed.
        let ctx = self.inner.as_ref().expect("the draft model is open").backend.context_length();
        let want = if len + 1 >= ctx { 0 } else { want.min(ctx - len - 1) };
        if want < 1 {
            return Ok(0);
        }
        let max = self.fed_len.min(len - 1); // the last history token is always re-fed: its logits are needed
        let mut common = 0;
        while common < max && self.fed[common] == hist[common] {
            common += 1;
        }
        if self.fed.len() < len + want {
            let new_len = (self.fed.len() * 2).max(len + want);
            self.fed.resize(new_len, 0);
        }
        let lim = vocab.min(self.vocab_size);

        // Probe a pipe first so that the prefill path matches Java's (the backend itself is used for the prefill chunks
        // before the pipe exists; a Rust pipe borrows the slot mutably).
        let mut use_pipe = false;
        if self.pipeline {
            let backend = &mut self.inner.as_mut().expect("the draft model is open").backend;
            if let Some(pipe) = backend.greedy_pipe(lim) {
                drop(pipe);
                use_pipe = true;
            }
        }
        if use_pipe {
            let backend = &mut self.inner.as_mut().expect("the draft model is open").backend;
            let hist_u32: Vec<u32> = hist[..len].iter().map(|&t| t as u32).collect();
            let mut pos = common;
            while pos < len - 1 {
                // the history before its last token: plain chunks, no logits needed
                let n = backend.max_batch().min(len - 1 - pos);
                backend.forward(&hist_u32[pos..pos + n], pos, None)?;
                pos += n;
            }
            self.fed[..len].copy_from_slice(&hist[..len]);
            self.fed_len = len;
            let backend = &mut self.inner.as_mut().expect("the draft model is open").backend;
            let mut pipe: Box<dyn GreedyPipe + '_> = backend.greedy_pipe(lim).expect("the pipe was available");
            pipe.submit(Some(hist[len - 1] as u32), len - 1)?;
            self.last_steps = 1;
            let mut m = 0;
            for j in 0..want {
                if j + 1 < want {
                    pipe.submit(None, len + j)?; // queued before step j is read
                    self.last_steps += 1;
                }
                let t = pipe.next()? as i32;
                out[m] = t;
                m += 1;
                if j + 1 < want {
                    self.fed[self.fed_len] = t; // fed by step j + 1, which is in flight
                    self.fed_len += 1;
                }
                if stop_ids.contains(&t) {
                    pipe.drain()?; // the step feeding the stop token finishes
                    break;
                }
            }
            return Ok(m);
        }

        let backend = &mut self.inner.as_mut().expect("the draft model is open").backend;
        let hist_u32: Vec<u32> = hist[..len].iter().map(|&t| t as u32).collect();
        let mut pos = common;
        while pos < len {
            let n = backend.max_batch().min(len - pos);
            let last = pos + n == len;
            backend.forward(&hist_u32[pos..pos + n], pos, if last { Some(&mut self.logits) } else { None })?;
            pos += n;
        }
        self.fed[..len].copy_from_slice(&hist[..len]);
        self.fed_len = len;
        let mut m = 0;
        loop {
            let mut best = 0;
            for i in 1..lim {
                if self.logits[i] > self.logits[best] {
                    best = i;
                }
            }
            let best = best as i32;
            out[m] = best;
            m += 1;
            self.last_steps += 1;
            if m == want || stop_ids.contains(&best) {
                break;
            }
            let one = [best as u32];
            let backend = &mut self.inner.as_mut().expect("the draft model is open").backend;
            backend.forward(&one, self.fed_len, Some(&mut self.logits))?;
            self.fed[self.fed_len] = best;
            self.fed_len += 1;
        }
        Ok(m)
    }

    /// Releases the draft's backend (its weights may be freed) and runs `afterClose`.
    pub fn close(&mut self) {
        if let Some(inner) = self.inner.take() {
            drop(inner);
        }
        if let Some(hook) = self.after_close.take() {
            hook();
        }
    }
}

impl Drop for DraftModel {
    fn drop(&mut self) {
        self.close();
    }
}
