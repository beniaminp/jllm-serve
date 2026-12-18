//! Port of `model/Backend.java` as a Rust design: the seam between the engine and the CPU and Metal backends, with the
//! `Model` / `SlotState` split of docs/30 §30.4.
//!
//! In Java a backend object is a model *and* one conversation's mutable state (KV cache, recurrent state, rotary
//! positions, scratch buffers); batched passes take other backend objects as arguments, which a `&mut self` method cannot
//! do in Rust. So the object is split in two:
//!
//! * [`Model`]: shared and immutable (`Arc<dyn Model>`): weights, architecture, thread pool or the one Metal device
//!   context, and *all the pass logic*. Every method that touches a conversation takes that conversation's
//!   [`SlotState`] as an argument, so two slots are two distinct `&mut` borrows and the Javadoc rule "the owners must be
//!   distinct, idle backends" is checked by the compiler.
//! * [`SlotState`]: one conversation's mutable state. Its concrete type belongs to the backend (`CpuSlot`, `MetalSlot`);
//!   the engine holds `Box<dyn SlotState>` and the model downcasts it through [`SlotState::as_any_mut`].
//!
//! The batched passes need activation buffers for up to `max_batch` rows; Java lends the buffers of one member
//! (`this`). Here they belong to the model (its `BatchGroup`, behind its device lock, which serializes passes as it does
//! today), so no lender argument exists and the rule "`this` must be one of the members" disappears.
//!
//! [`Backend`] is a small facade (`Arc<dyn Model>` + `Box<dyn SlotState>`) with the Java method names for the engine's
//! single-slot code. The mapping of the 36 Java methods is in `rust/docs/04-model-architecture.md` §4.6.
//!
//! Token ids are `u32` (docs/30 §30.4); positions and counts are `usize`.
#![forbid(unsafe_code)]

use jllm_base::{Error, Result, Value};
use jllm_kv::KvSequence;
use std::any::Any;
use std::io::{Read, Write};
use std::sync::Arc;

use crate::rope::RopePositions;

/// The error of an optional operation the backend does not have (Java's `UnsupportedOperationException`).
fn unsupported(name: &str, what: &str) -> Error {
    Error::Unsupported(format!("{name} {what}"))
}

/// One conversation's mutable state in a backend: the KV sequence or the recurrent state, the rotary positions, the
/// scratch buffers of single-slot passes. Created by [`Model::new_slot`]; dropping it frees the memory (Java `close()`).
pub trait SlotState: Any + Send {
    /// For the downcast to the backend's own slot type.
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;

    /// The block table of this slot's paged KV cache (`backend.kv-paged`, docs/24), or `None` when its cache is flat
    /// (Java `Backend.kvSequence()`). The engine uses it to take over blocks other conversations computed and to publish
    /// its own once their tokens are final.
    fn kv_sequence(&self) -> Option<&dyn KvSequence> {
        None
    }

    /// The same, mutable (`adopt`, `publish`, `truncate`, ... are K1's methods on [`KvSequence`]).
    fn kv_sequence_mut(&mut self) -> Option<&mut dyn KvSequence> {
        None
    }

    /// Whether [`Model::set_rope_positions`] has left non-plain rotary positions in some cache slots; such a slot cannot
    /// join [`Model::forward_batch`] (the batch uses one table for all rows).
    fn rope_positions_custom(&self) -> bool {
        false
    }

    /// Whether [`Model::mtp_draft`] can be called now: the head follows every position passed so far.
    fn mtp_ready(&self) -> bool {
        false
    }

    /// A detached reader of the rows of positions `[0, n)` that another thread can use while this slot serves requests
    /// that only write positions `>= n` (Java `canSaveWhileServing` + `saveStateWhileServing`); `None` when the slot's
    /// cache cannot be read that way. A flat cache hands out an `Arc` of its row store, so no `&` borrow of the slot
    /// crosses threads.
    fn state_reader(&self) -> Option<Arc<dyn StateReader>> {
        None
    }
}

/// Reads saved-state bytes of positions `[0, n)` of a slot from another thread ([`SlotState::state_reader`]).
pub trait StateReader: Send + Sync {
    /// Writes what [`Model::save_state`] would write for positions `[0, n)`. The caller guarantees that these positions are
    /// not written meanwhile; this method only reads them.
    fn write(&self, n: usize, out: &mut dyn Write) -> Result<()>;
}

/// A frozen copy of the first `n` positions' rows that another thread can write out ([`Model::snapshot_state`]).
/// Dropping it releases the retained blocks (Java `close()`).
pub trait StateSnapshot: Send {
    /// Writes what [`Model::save_state`] would have written for the positions at the time of the snapshot.
    fn write(&self, out: &mut dyn Write) -> Result<()>;
}

/// Pipelined greedy decoding: each step feeds one token and leaves the argmax of its logits on the device, where the next
/// step can read it, so the next step is queued before the CPU has looked at the previous token. Used by the engine for
/// greedy requests without penalties. The pipe borrows the slot mutably ([`Model::greedy_pipe`]), so "no other method of
/// the backend may be called while steps are in flight" is a compile-time rule.
pub trait GreedyPipe {
    /// Queues the step that feeds `token` at `pos`, or with `None` the argmax of the step before (Java `token < 0`).
    fn submit(&mut self, token: Option<u32>, pos: usize) -> Result<()>;

    /// The argmax token of the oldest step not read yet (waits for that step only).
    fn next(&mut self) -> Result<u32>;

    /// Steps submitted and not read yet.
    fn pending(&self) -> usize;

    /// Waits for every step in flight and drops their unread results (their cache rows are simply overwritten later).
    fn drain(&mut self) -> Result<()>;
}

/// One row of a [`Model::forward_batch`] pass: `token` at `pos` of `slot`, its logits to `logits`.
pub struct BatchRow<'a> {
    pub slot: &'a mut dyn SlotState,
    pub token: u32,
    pub pos: usize,
    pub logits: &'a mut [f32],
}

/// Where a [`Segment`]'s logits go (Java's `logits` array together with `stride`).
pub enum SegmentLogits<'a> {
    /// A prefill chunk that is not the prompt's last: nobody wants logits (Java `null`).
    None,
    /// The last row's logits (Java `stride == 0`), `vocab` values.
    Last(&'a mut [f32]),
    /// Every row's logits, row `i` at `i * stride` (Java `stride > 0`: the verification of a speculative draft).
    Rows { out: &'a mut [f32], stride: usize },
}

/// One piece of one conversation in a [`Model::forward_mixed`] pass: `tokens` at positions `[pos, pos + tokens.len())` of
/// `slot`'s cache (Java `Backend.Segment`, whose `owner` was a backend).
pub struct Segment<'a> {
    pub slot: &'a mut dyn SlotState,
    pub tokens: &'a [u32],
    pub pos: usize,
    pub logits: SegmentLogits<'a>,
}

/// The shared, immutable half of a backend: the model and the pass logic. See the module documentation.
pub trait Model: Send + Sync {
    /// Java `name()`.
    fn name(&self) -> &str;

    /// Maximum sequence length (KV cache capacity). Java `contextLength()`.
    fn context_length(&self) -> usize;

    /// Maximum number of tokens per [`Model::forward`] call (prefill chunk size). Java `maxBatch()`.
    fn max_batch(&self) -> usize;

    /// A fresh conversation state (replaces Java's `ModelLoader.newBackend` per slot; the weights, the thread pool and the
    /// Metal context stay shared).
    fn new_slot(&self) -> Result<Box<dyn SlotState>>;

    /// Runs `tokens` occupying sequence positions `[pos, pos + tokens.len())`, appending their keys/values to the slot's
    /// cache. Positions after `pos + tokens.len()` are considered invalid afterwards. `logits`: `None` = a prefill chunk
    /// whose logits nobody wants (Java passes `null`), else it receives the logits of the last token.
    ///
    /// **Prefill and decode are not bit-identical** (docs/07 §7.14): a backend may compute an `n > 1` call with different
    /// kernels than an `n == 1` call, so a result depends on the sequence of `forward` calls, not on the token sequence alone.
    fn forward(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits: Option<&mut [f32]>) -> Result<()>;

    /// Like [`Model::forward`] but returns the logits of *every* token of the chunk: row `i` (the distribution after
    /// `tokens[i]`) goes to `logits_out[i * stride ..]`, `min(head rows, stride)` values each. The K/V of all positions are
    /// appended; a caller that accepts only a prefix simply continues from the shorter position. Used to verify speculative
    /// drafts in one pass. The default runs single-token steps (Java `forwardAll`).
    fn forward_all(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits_out: &mut [f32], stride: usize) -> Result<()> {
        let mut row = vec![0f32; stride];
        for i in 0..tokens.len() {
            self.forward(slot, &tokens[i..=i], pos + i, Some(&mut row))?;
            logits_out[i * stride..(i + 1) * stride].copy_from_slice(&row);
        }
        Ok(())
    }

    /// Whether [`Model::forward_embeds`] works: the backend can start a forward pass from embedding vectors (the output of
    /// a vision encoder) instead of token ids.
    fn supports_embeds(&self) -> bool {
        false
    }

    /// Like [`Model::forward`] for `n` positions `[pos, pos + n)` whose input is not looked up in the embedding table but
    /// given: `embeds[i * dim ..]` is the residual-stream input of position `pos + i` (`dim` = the hidden size, used as it
    /// is: no embedding scale). `deepstack`: Qwen3-VL's deepstack, `deepstack[l]` (the layout of `embeds`) is added to the
    /// hidden state of these positions after layer `l`, for `l < deepstack.len()`; `None` = none. Merges Java's two
    /// `forwardEmbeds` overloads. Only when [`Model::supports_embeds`].
    fn forward_embeds(&self, slot: &mut dyn SlotState, embeds: &[f32], n: usize, pos: usize, deepstack: Option<&[&[f32]]>, logits: Option<&mut [f32]>) -> Result<()> {
        let _ = (slot, embeds, n, pos, deepstack, logits);
        Err(unsupported(self.name(), "cannot run from embeddings"))
    }

    /// Whether [`Model::forward_embeds_bidirectional`] works: attention inside a picture that runs both ways (Gemma 3).
    fn supports_bidirectional_span(&self) -> bool {
        false
    }

    /// [`Model::forward_embeds`] for a picture whose `n` tokens attend to each other in both directions (Gemma 3): the keys
    /// and values of all `n` rows are stored first, and every row attends to the keys `[0, pos + n)`. The rows must be one
    /// pass: `n` is at most [`Model::max_batch`]. Only when [`Model::supports_bidirectional_span`].
    fn forward_embeds_bidirectional(&self, slot: &mut dyn SlotState, embeds: &[f32], n: usize, pos: usize, logits: Option<&mut [f32]>) -> Result<()> {
        let _ = (slot, embeds, n, pos, logits);
        Err(unsupported(self.name(), "cannot attend both ways inside a picture"))
    }

    /// Replaces the rotary positions of cache slots `[from, context_length)` with `p` (Qwen-VL's M-RoPE), or with the plain
    /// slot number when `p` is `None`. Keys already in the cache keep the rotation they were stored with. Returns `false`,
    /// changing nothing, when the backend cannot.
    fn set_rope_positions(&self, slot: &mut dyn SlotState, from: usize, p: Option<&RopePositions>) -> Result<bool> {
        let _ = (slot, from);
        Ok(p.is_none())
    }

    /// Decodes one token for each of several slots of this model in one pass: the projections, the MLP and the LM head go
    /// over all the rows at once (the weights are read once for the whole batch), while each row's attention uses its own
    /// slot's cache at its own position. Returns `Ok(false)`, having done nothing, when the backend cannot (the caller then
    /// runs them one by one). The rows hold distinct slots by construction.
    fn forward_batch(&self, rows: &mut [BatchRow<'_>]) -> Result<bool> {
        let _ = rows;
        Ok(false)
    }

    /// Runs several conversations' pieces in *one* forward pass: the projections, the MLP and the LM head go over all the
    /// rows at once, while rotary embedding, the cache store and attention run per segment in its slot's cache, a
    /// multi-token segment exactly as [`Model::forward`] would run it alone and a single-token one as
    /// [`Model::forward_batch`] runs a row (docs/25). The slots are distinct by construction; the total number of rows is
    /// at most [`Model::max_batch`]. Returns `Ok(false)`, having done nothing, when the backend cannot.
    fn forward_mixed(&self, segments: &mut [Segment<'_>]) -> Result<bool> {
        let _ = segments;
        Ok(false)
    }

    /// A point between two passes of one generation, where `n` positions of the cache hold the first `n` tokens of
    /// `tokens()`: a scheduler may pause the conversation here (its blocks are given back to the pool, which may spill them
    /// while others run) and bring it back before returning. Returns the number of positions that are valid afterwards, `n`
    /// unless something could not be brought back. The default does nothing. `cancelled` is polled while paused.
    fn checkpoint(&self, slot: &mut dyn SlotState, tokens: &dyn Fn() -> Vec<u32>, n: usize, cancelled: &dyn Fn() -> bool) -> Result<usize> {
        let _ = (slot, tokens, cancelled);
        Ok(n)
    }

    /// The machine's thermal state as the GPU driver reports it: 0 nominal, 1 fair, 2 serious, 3 critical; -1 when the
    /// backend cannot tell (the CPU backend, an old native library).
    fn thermal_state(&self) -> i32 {
        -1
    }

    /// Whether the state after tokens `[0, N)` can be rewound to an earlier position. A KV cache can (positions past `pos`
    /// are simply overwritten); a recurrent state (Mamba) cannot, so the engine then reuses the cache only when the new
    /// prompt extends everything that was fed before, and otherwise restarts at position 0.
    fn supports_prefix_reuse(&self) -> bool {
        true
    }

    // ------------------------------------------------------------------ multi-token prediction (Qwen3.5 GGUF)

    /// Whether the model has a multi-token-prediction head this backend can run (`Qwen3NextMtp`).
    fn has_mtp(&self) -> bool {
        false
    }

    /// Turns the head on or off. While on, every forward pass also feeds the head (its own KV cache and the hidden state of
    /// the last position). Takes effect from the next prompt (position 0).
    fn enable_mtp(&self, slot: &mut dyn SlotState, on: bool) -> Result<()> {
        let _ = (slot, on);
        Err(unsupported(self.name(), "has no multi-token-prediction head"))
    }

    /// The head's guess for the token that will follow `token`, which the model has just chosen to follow the last position
    /// it processed and which is fed next: the head's logits (vocabulary-sized) go to `logits`.
    fn mtp_draft(&self, slot: &mut dyn SlotState, token: u32, logits: &mut [f32]) -> Result<()> {
        let _ = (slot, token, logits);
        Err(unsupported(self.name(), "has no multi-token-prediction head"))
    }

    /// Whether [`Model::checkpoint_state`] / [`Model::rollback_state`] work: before a verification pass of two tokens the
    /// recurrent state is armed to be kept after the first of them, and when the draft (the second) is rejected the state is
    /// put back to that point (the KV cache needs nothing: later positions are overwritten).
    fn supports_rollback(&self) -> bool {
        false
    }

    /// Arms the next pass ([`Model::forward_all`] of two tokens): the recurrent state and the head's bookkeeping as they are
    /// after its *first* token can be restored by [`Model::rollback_state`]. One checkpoint is kept.
    fn checkpoint_state(&self, slot: &mut dyn SlotState) -> Result<()> {
        let _ = slot;
        Err(unsupported(self.name(), "cannot checkpoint its state"))
    }

    /// Puts the state to what it was after the first `keep` (= 1) tokens of the pass armed by [`Model::checkpoint_state`].
    fn rollback_state(&self, slot: &mut dyn SlotState, keep: usize) -> Result<()> {
        let _ = (slot, keep);
        Err(unsupported(self.name(), "cannot roll back its state"))
    }

    // ------------------------------------------------------------------ saving and copying the cache

    /// The layout of [`Model::save_state`]'s output (cache type and shape), or `None` when this backend cannot save its
    /// state. A saved state is only loaded into a backend reporting the same format.
    fn state_format(&self) -> Option<String> {
        None
    }

    /// Writes the state after positions `[0, n)` (the KV cache). Only when [`Model::state_format`] is `Some`.
    fn save_state(&self, slot: &dyn SlotState, n: usize, out: &mut dyn Write) -> Result<()> {
        let _ = (slot, n, out);
        Err(unsupported(self.name(), "cannot save its cache"))
    }

    /// Replaces the state of positions `[0, n)` with what [`Model::save_state`] wrote.
    fn load_state(&self, slot: &mut dyn SlotState, n: usize, input: &mut dyn Read) -> Result<()> {
        let _ = (slot, n, input);
        Err(unsupported(self.name(), "cannot load a saved cache"))
    }

    /// Replaces the state of positions `[0, n)` with the first `n` positions of what [`Model::save_state`] wrote for
    /// `stored >= n` positions, and consumes all of it. Lets a saved conversation that shares only a prefix with a prompt be
    /// loaded without reading the rest. The default handles `n == stored` only (Java's three-argument `loadState`).
    fn load_state_prefix(&self, slot: &mut dyn SlotState, n: usize, stored: usize, input: &mut dyn Read) -> Result<()> {
        if n != stored {
            return Err(unsupported(self.name(), "cannot load part of a saved cache"));
        }
        self.load_state(slot, n, input)
    }

    /// Whether [`SlotState::state_reader`] hands out a reader: positions `[0, n)` can be written out by another thread while
    /// the slot serves requests that leave them alone (Java `canSaveWhileServing`).
    fn can_save_while_serving(&self) -> bool {
        false
    }

    /// Freezes positions `[0, n)` for a background save without copying them: a paged cache retains the blocks, and
    /// whoever writes one afterwards copies it first. `None` when the backend has no such cache (the flat caches are saved
    /// through [`SlotState::state_reader`] and the engine waits before overwriting what is still being written).
    fn snapshot_state(&self, slot: &mut dyn SlotState, n: usize) -> Result<Option<Box<dyn StateSnapshot>>> {
        let _ = (slot, n);
        Ok(None)
    }

    /// Replaces the state of positions `[0, n)` of `dst` with that of `src`, another slot of this model with the same
    /// [`Model::state_format`]: copying a finished prefix costs a memory copy instead of a prefill. Two slots are two
    /// distinct borrows (`&mut` and `&`), which is what Java's `copyStateFrom(Backend other, int n)` could not express.
    fn copy_state_from(&self, dst: &mut dyn SlotState, src: &dyn SlotState, n: usize) -> Result<()> {
        let _ = (dst, src, n);
        Err(unsupported(self.name(), "cannot copy a cache"))
    }

    /// A [`GreedyPipe`] over the token ids `[0, vocab)`, or `None` when this backend has none. The pipe borrows the slot.
    fn greedy_pipe<'a>(&'a self, slot: &'a mut dyn SlotState, vocab: usize) -> Option<Box<dyn GreedyPipe + 'a>> {
        let _ = (slot, vocab);
        None
    }

    /// The pipe's model-side state, without borrowing a slot: a [`Member`](jllm_engine) layer can own this and lend
    /// the slot to each call (`BatchGroup.Member.greedyPipe` delegates to the inner backend while the slot is alone).
    fn greedy_pipe_state(&self, _vocab: usize) -> Option<Box<dyn Any>> {
        None
    }

    /// One step of a slot-less pipe: queues the step that feeds `token` at `pos` (or `None`: the previous step's argmax).
    fn greedy_pipe_submit(
        &self,
        _slot: &mut dyn SlotState,
        _state: &mut dyn Any,
        _token: Option<u32>,
        _pos: usize,
    ) -> Result<()> {
        Err(unsupported(self.name(), "has no greedy pipe"))
    }

    fn greedy_pipe_next(&self, _state: &mut dyn Any) -> Result<u32> {
        Err(unsupported(self.name(), "has no greedy pipe"))
    }

    fn greedy_pipe_pending(&self, _state: &dyn Any) -> usize {
        0
    }

    fn greedy_pipe_drain(&self, _state: &mut dyn Any) -> Result<()> {
        Ok(())
    }

    /// Where this backend's memory is and what the planner decided (docs/26 §26.2.7), as a JSON-ready tree. The default
    /// describes the paged pool when the slot has one, else `None`.
    fn memory_report(&self, slot: &dyn SlotState) -> Option<Value> {
        slot.kv_sequence().map(|s| s.pool_report())
    }
}

/// `Backend.skipState`, the non-seekable branch: skips `bytes` of a saved state by reading them.
pub fn skip_state(input: &mut dyn Read, mut bytes: u64) -> Result<()> {
    let mut buf = vec![0u8; bytes.min(1 << 16) as usize];
    while bytes > 0 {
        let want = bytes.min(buf.len() as u64) as usize;
        let r = input.read(&mut buf[..want])?;
        if r == 0 {
            return Err(Error::Io(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "the saved cache file is truncated")));
        }
        bytes -= r as u64;
    }
    Ok(())
}

/// `Backend.skipState`, the seekable branch (a file): a seek.
pub fn skip_state_seek<S: std::io::Seek>(input: &mut S, bytes: u64) -> Result<()> {
    if bytes > 0 {
        input.seek(std::io::SeekFrom::Current(bytes as i64))?;
    }
    Ok(())
}

/// A [`Model`] and one of its slots, with the method names and shapes of the Java `Backend` for the engine's single-slot
/// code. Dropping it frees the slot (Java `close()`); the model lives on while other slots hold it.
pub struct Backend {
    model: Arc<dyn Model>,
    slot: Box<dyn SlotState>,
}

impl Backend {
    /// A new slot of `model`.
    pub fn new(model: Arc<dyn Model>) -> Result<Backend> {
        let slot = model.new_slot()?;
        Ok(Backend { model, slot })
    }

    pub fn model(&self) -> &Arc<dyn Model> {
        &self.model
    }

    pub fn slot(&self) -> &dyn SlotState {
        &*self.slot
    }

    pub fn slot_mut(&mut self) -> &mut dyn SlotState {
        &mut *self.slot
    }

    pub fn name(&self) -> &str {
        self.model.name()
    }

    pub fn context_length(&self) -> usize {
        self.model.context_length()
    }

    pub fn max_batch(&self) -> usize {
        self.model.max_batch()
    }

    pub fn forward(&mut self, tokens: &[u32], pos: usize, logits: Option<&mut [f32]>) -> Result<()> {
        self.model.forward(&mut *self.slot, tokens, pos, logits)
    }

    pub fn forward_all(&mut self, tokens: &[u32], pos: usize, logits_out: &mut [f32], stride: usize) -> Result<()> {
        self.model.forward_all(&mut *self.slot, tokens, pos, logits_out, stride)
    }

    pub fn supports_embeds(&self) -> bool {
        self.model.supports_embeds()
    }

    pub fn forward_embeds(&mut self, embeds: &[f32], n: usize, pos: usize, deepstack: Option<&[&[f32]]>, logits: Option<&mut [f32]>) -> Result<()> {
        self.model.forward_embeds(&mut *self.slot, embeds, n, pos, deepstack, logits)
    }

    pub fn set_rope_positions(&mut self, from: usize, p: Option<&RopePositions>) -> Result<bool> {
        self.model.set_rope_positions(&mut *self.slot, from, p)
    }

    pub fn rope_positions_custom(&self) -> bool {
        self.slot.rope_positions_custom()
    }

    pub fn kv_sequence(&self) -> Option<&dyn KvSequence> {
        self.slot.kv_sequence()
    }

    pub fn memory_report(&self) -> Option<Value> {
        self.model.memory_report(&*self.slot)
    }

    pub fn save_state(&self, n: usize, out: &mut dyn Write) -> Result<()> {
        self.model.save_state(&*self.slot, n, out)
    }

    pub fn load_state(&mut self, n: usize, input: &mut dyn Read) -> Result<()> {
        self.model.load_state(&mut *self.slot, n, input)
    }

    pub fn greedy_pipe(&mut self, vocab: usize) -> Option<Box<dyn GreedyPipe + '_>> {
        self.model.greedy_pipe(&mut *self.slot, vocab)
    }

    /// `copyStateFrom(other, n)`: both must be slots of the same model (checked with `Arc::ptr_eq`, the Java "same
    /// `ModelWeights` object" rule).
    pub fn copy_state_from(&mut self, other: &Backend, n: usize) -> Result<()> {
        if !Arc::ptr_eq(&self.model, &other.model) {
            return Err(Error::invalid("copy_state_from: the slots belong to different models"));
        }
        self.model.copy_state_from(&mut *self.slot, &*other.slot, n)
    }

    /// `forwardBatch(members, tokens, positions, logits)`: member `i` gets `tokens[i]` at `positions[i]` and its logits in
    /// `logits[i]`. `members` are distinct by construction (`&mut` borrows) and must share one model. Returns `Ok(false)`,
    /// having done nothing, when the model cannot batch or a member has custom rope positions.
    pub fn forward_batch(members: &mut [&mut Backend], tokens: &[u32], positions: &[usize], logits: &mut [&mut [f32]]) -> Result<bool> {
        let Some(first) = members.first() else { return Ok(true) };
        let model = first.model.clone();
        if members.iter().any(|m| !Arc::ptr_eq(&m.model, &model) || m.slot.rope_positions_custom()) {
            return Ok(false);
        }
        let mut rows: Vec<BatchRow<'_>> = members
            .iter_mut()
            .zip(logits.iter_mut())
            .enumerate()
            .map(|(i, (m, l))| BatchRow { slot: &mut *m.slot, token: tokens[i], pos: positions[i], logits: l })
            .collect();
        model.forward_batch(&mut rows)
    }

    /// A [`Segment`] of this slot for [`Model::forward_mixed`] (Java `new Segment(owner, ...)`).
    pub fn segment<'a>(&'a mut self, tokens: &'a [u32], pos: usize, logits: SegmentLogits<'a>) -> Segment<'a> {
        Segment { slot: &mut *self.slot, tokens, pos, logits }
    }
}
