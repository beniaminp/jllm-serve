//! BPE / SentencePiece tokenizers, GGUF vocabularies, chat templates.
//!
//! Port of the Java package `org.robomiri.jllm.tokenizer` (work packages T1, T2, T3 of docs/30 §30.9.4):
//!
//! | Java | Rust |
//! |---|---|
//! | `Tokenizer`, `Tokenizer.SequenceEncoder` | [`tokenizer`] |
//! | `AddedTokenTrie`, `LongLongMap` | [`added_trie`], [`long_map`] |
//! | `Normalizers`, `PreTokenizers` | [`normalizers`], [`pretokenizers`] (regex flavour: [`jregex`]) |
//! | `Unigram`, `SpmGreedy` | [`unigram`], [`spm_greedy`] |
//! | `StreamDecoder` | [`stream_decoder`] |
//! | `ChatTemplate` | [`chat_template`] |
//! | `GgufTokenizer`, `GgufPre` | [`gguf_tokenizer`], [`gguf_pre`] |
//! | `PromptCache` | [`prompt_cache`] |
//!
//! See `rust/docs/03-tokenizer.md`.

// The ports keep the Java loops (`for i in first..m.len()`) so that each line can be compared with its original.
#![allow(clippy::needless_range_loop, clippy::collapsible_if)]
#![forbid(unsafe_code)]

pub mod added_trie;
pub mod chat_template;
pub mod gguf_pre;
pub mod gguf_tokenizer;
pub mod javatext;
pub mod jregex;
mod jsonx;
pub mod long_map;
pub mod normalizers;
pub mod pretokenizers;
pub mod prompt_cache;
pub mod spm_greedy;
pub mod stream_decoder;
pub mod tokenizer;
pub mod unigram;

pub use chat_template::{ChatTemplate, Message};
pub use gguf_tokenizer::{GgufMetadata, GgufTokenizerError, GgufTokenizerSpec, UnsupportedPreTokenizer};
pub use prompt_cache::PromptCache;
pub use stream_decoder::StreamDecoder;
pub use tokenizer::{SequenceEncoder, Tokenizer, IMAGE_MARK, IMAGE_MARK_TEXT};
