//! Port of `sampling/TokenConstraint.java`: which tokens may come next (constrained decoding).

use jllm_base::Result;
use jllm_tokenizer::Tokenizer;
use std::sync::Arc;

/// Restricts which tokens may come next (constrained decoding, e.g. [`JsonConstraint`](super::JsonConstraint) for
/// OpenAI's `response_format`, [`ToolCallConstraint`](super::ToolCallConstraint) for tool calls). One instance per
/// generated sequence: it tracks the output so far. The engine asks [`allows`](Self::allows) only for the
/// candidates the sampler considers (most likely first), so a check may cost a little but must not be done for the
/// whole vocabulary on every step.
///
/// `allows` and `allowed_tokens` take `&mut self` because a check may fill the constraint's lazily computed mask
/// (Java mutated private fields there).
pub trait TokenConstraint: Send {
    /// Whether appending `token` keeps the output a valid prefix. Never true for end-of-sequence tokens.
    fn allows(&mut self, token: i32) -> bool;

    /// Appends a token the sampler chose (one [`allows`](Self::allows) said yes to). An error (Java:
    /// `IllegalArgumentException`) when the token is not valid here.
    fn accept(&mut self, token: i32) -> Result<()>;

    /// Whether the output is complete as it stands, so that an end-of-sequence token may be chosen now.
    fn can_end(&self) -> bool;

    /// Whether the output is complete and nothing more may follow: the engine then ends with finish reason "stop".
    fn must_end(&self) -> bool;

    /// Whether almost every token is allowed right now (free text between tool calls): the sampler then draws as if
    /// unconstrained and only falls back to the masked distribution when the drawn token is not allowed
    /// ([`Sampler::sample_constrained`](super::Sampler::sample_constrained)).
    fn relaxed(&self) -> bool {
        false
    }

    /// Every token allowed now (end-of-sequence tokens aside), in id order, when that set is small and known or
    /// cheap to find; else `None`. The sampler then picks among these instead of scanning the vocabulary.
    ///
    /// `compute`: whether to work it out now if it is not known (the sampler found no allowed token among the most
    /// likely ones); else only a known set is returned.
    fn allowed_tokens(&mut self, _compute: bool) -> Option<Arc<[i32]>> {
        None
    }

    /// An independent copy in the same state (speculative decoding checks drafted tokens on a copy), or `None` when
    /// the constraint cannot be copied (the engine then does not speculate under it).
    fn copy(&self) -> Option<Box<dyn TokenConstraint>> {
        None
    }

    /// Jump-forward: tokens that must come next whatever the model prefers, because the constraint allows exactly
    /// one continuation (e.g. `{"name": "` after a tool-call tag). The engine appends them without sampling and
    /// runs them through the model in one pass. At most `max`; empty when nothing is forced.
    ///
    /// `tok` is the tokenizer the forced text is encoded with.
    fn jump(&self, _tok: &Tokenizer, _max: usize) -> Vec<i32> {
        Vec::new()
    }
}
