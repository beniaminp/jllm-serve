//! Port of `engine/MediaPrompt.java` (types only: vision and audio fill it later, work packages V3 and A*).
//!
//! A prompt with pictures: the usual token ids plus the ranges ([`Span`]) that are fed as embedding vectors. The ids inside a
//! span are placeholders; [`MediaPrompt::identity`] carries a picture-specific id (>= 2^30) instead, which the cache
//! bookkeeping compares so that two pictures are two different prefixes. Those ids never reach a backend.
#![forbid(unsafe_code)]

use super::error::{EngineError, Result};
use jllm_model::rope::RopePositions;
use sha2::{Digest, Sha256};

/// A picture handed to an engine's vision context (the picture side of `vision/Rgb.java` without a crate cycle:
/// `jllm-engine` does not depend on `jllm-media`).
#[derive(Clone, Copy, Debug)]
pub struct VisionImage<'a> {
    pub width: usize,
    pub height: usize,
    /// `3 * width * height` bytes, RGB row by row.
    pub data: &'a [u8],
}

/// What an engine's `setVision` object provides (implemented by `jllm_media::vision::VisionContext`): expands the
/// picture marks of a prepared prompt into placeholders, embeddings, spans and rotary positions.
pub trait MediaVision: Send + Sync {
    fn build(&self, ids: &[i32], images: &[VisionImage<'_>]) -> Result<MediaPrompt>;
    fn close(&self);
    /// Milliseconds the last `build` spent encoding new pictures (Java `VisionContext.lastEncodeMs`).
    fn last_encode_ms(&self) -> f64 {
        0.0
    }
    /// Pictures the last `build` had to encode (the others came from the context's cache).
    fn last_encoded_images(&self) -> usize {
        0
    }
}

/// First of the ids [`MediaPrompt::identity`] puts inside spans.
pub const VIRTUAL_BASE: i32 = 1 << 30;

/// One picture's place in the prompt.
#[derive(Clone, Debug)]
pub struct Span {
    pub start: usize,
    pub length: usize,
    /// Identifies the picture and how it was encoded.
    pub hash: String,
    /// `length x dim` floats.
    pub embeds: Vec<f32>,
    /// Qwen3-VL: extra features of the same shape added to the hidden state after layer 0, 1, ...
    pub deepstack: Option<Vec<Vec<f32>>>,
}

impl Span {
    pub fn new(start: usize, length: usize, hash: impl Into<String>, embeds: Vec<f32>) -> Span {
        Span { start, length, hash: hash.into(), embeds, deepstack: None }
    }

    pub fn end(&self) -> usize {
        self.start + self.length
    }

    /// Floats per row.
    pub fn dim(&self) -> usize {
        self.embeds.len().checked_div(self.length).unwrap_or(0)
    }
}

pub struct MediaPrompt {
    tokens: Vec<i32>,
    identity: Vec<i32>,
    spans: Vec<Span>,
    rope: Option<RopePositions>,
    non_causal: bool,
}

/// `VIRTUAL_BASE` + 30 bits of the SHA-256 of the hash string.
pub fn virtual_id(hash: &str) -> i32 {
    let d = Sha256::digest(hash.as_bytes());
    let v = u32::from_be_bytes([d[0], d[1], d[2], d[3]]);
    VIRTUAL_BASE | (v & (VIRTUAL_BASE as u32 - 1)) as i32
}

impl MediaPrompt {
    /// `rope`: rotary positions when slots are not positions (Qwen-VL); `non_causal`: the picture tokens attend to each other
    /// both ways (Gemma 3), a span is then fed in one pass.
    pub fn new(tokens: Vec<i32>, spans: Vec<Span>, rope: Option<RopePositions>, non_causal: bool) -> Result<MediaPrompt> {
        let mut identity = tokens.clone();
        let mut prev_end = 0;
        for s in &spans {
            if s.start < prev_end || s.end() > tokens.len() {
                return Err(EngineError::invalid("spans overlap or leave the prompt"));
            }
            prev_end = s.end();
            identity[s.start..s.end()].fill(virtual_id(&s.hash));
        }
        Ok(MediaPrompt { tokens, identity, spans, rope, non_causal })
    }

    /// The prompt ids with placeholders in the spans: what the text model, the sampler and the speculator see.
    pub fn tokens(&self) -> &[i32] {
        &self.tokens
    }

    /// The prompt ids with a picture-specific id in each span: what cache bookkeeping compares.
    pub fn identity(&self) -> &[i32] {
        &self.identity
    }

    pub fn spans(&self) -> &[Span] {
        &self.spans
    }

    pub fn rope(&self) -> Option<&RopePositions> {
        self.rope.as_ref()
    }

    pub fn non_causal(&self) -> bool {
        self.non_causal
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// The span that contains position `pos`.
    pub fn span_at(&self, pos: usize) -> Option<&Span> {
        for s in &self.spans {
            if pos < s.start {
                return None;
            }
            if pos < s.end() {
                return Some(s);
            }
        }
        None
    }

    /// The first position after `pos` where a span starts (the prompt's length if none).
    pub fn next_span_start(&self, pos: usize) -> usize {
        self.spans.iter().find(|s| s.start > pos).map_or(self.tokens.len(), |s| s.start)
    }

    /// Same pictures at the same places as `o`'s hashes say.
    pub fn same_media(&self, o: &MediaPrompt) -> bool {
        self.identity == o.identity
    }
}
