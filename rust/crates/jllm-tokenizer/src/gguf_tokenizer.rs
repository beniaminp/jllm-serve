//! Port of `tokenizer/GgufTokenizer.java`.
//!
//! Builds a [`Tokenizer`] from the tokenizer metadata of a GGUF file (`tokenizer.ggml.*`) by writing the
//! `tokenizer.json` the same tokenizer has in the Hugging Face ecosystem and loading that, so the encoder is the one all
//! other models use. The reference is llama.cpp's own tokenizer (build b11669): what it produces for a text is what this
//! module must produce.
//!
//! * `tokenizer.ggml.model = gpt2`: byte-level BPE. The tokens are the vocabulary, `merges` the merge list, `token_type`
//!   separates control / user-defined / unknown tokens (added tokens: special, resp. not) from the vocabulary;
//!   `tokenizer.ggml.pre` selects the pre-tokenizer ([`crate::gguf_pre`]: a list of regular expressions applied one
//!   after the other, plus `ignore_merges`). A missing pre is llama.cpp's "default" (GPT-NeoX); a value this build does
//!   not know is refused ([`GgufTokenizerError::UnsupportedPreTokenizer`]), so the caller can fetch the original
//!   tokenizer.json instead of tokenizing differently.
//! * `llama`: SentencePiece (Llama 2, Mistral, Gemma, Phi-3...). The file stores scores instead of merges; llama.cpp
//!   merges the adjacent pair whose concatenation is a token with the best score, leftmost first, and spells characters
//!   that are no token as `<0xXX>` bytes ([`crate::spm_greedy`]). Spaces become `U+2581`; a dummy prefix is added in
//!   front of the text and of the text after every special token when `add_space_prefix` (the default) is set.
//! * `t5`: SentencePiece unigram (T5-style encoders). Tokens and scores become the Unigram vocabulary (Viterbi
//!   segmentation), `precompiled_charsmap` the `Precompiled` normalizer, `remove_extra_whitespaces` a whitespace split
//!   and `add_space_prefix` the Metaspace prefix, as in the Hugging Face conversion of such models.
//!
//! Special tokens in the text are found as llama.cpp finds them: the tokens of type CONTROL, USER_DEFINED and UNKNOWN
//! (plus those it promotes to control by name, [`CONTROL_BY_NAME`]) are matched literally. For Phi-3 (`general.name`
//! contains "phi-3" / "phi3") they swallow the whitespace after them (llama.cpp's `LLAMA_TOKEN_ATTR_RSTRIP`), except
//! `<unk>`, `<s>` and `<|endoftext|>`.
//!
//! The GGUF file itself is read by `jllm-formats`; this module only sees [`GgufMetadata`], the few typed getters it
//! needs, so that the crate does not depend on how the file is parsed.

use crate::gguf_pre;
use crate::tokenizer::Tokenizer;
use indexmap::IndexMap;
use jllm_base::{Error, Value};
use std::collections::HashSet;
use std::fmt;

/// `tokenizer.ggml.token_type` values.
pub const NORMAL: i64 = 1;
pub const UNKNOWN: i64 = 2;
pub const CONTROL: i64 = 3;
pub const USER_DEFINED: i64 = 4;
pub const UNUSED: i64 = 5;
pub const BYTE: i64 = 6;

/// The `tokenizer.ggml.pre` values with a pre-tokenizer in this build (llama.cpp's `LLAMA_VOCAB_PRE_TYPE_*`, see
/// [`crate::gguf_pre`]); a file that names another one is refused.
pub fn known_pre() -> std::collections::BTreeSet<String> {
    gguf_pre::names()
}

/// Tokens llama.cpp promotes to control tokens whatever the file's `token_type` says (it logs "control-looking token ...
/// was not control-type" and overrides): the end-of-turn / end-of-generation markers and the fill-in-the-middle
/// markers, so that they are matched in the text as single tokens.
pub const CONTROL_BY_NAME: &[&str] = &[
    "<|eot_id|>", "<|im_end|>", "<|end|>", "<end_of_turn>", "<|endoftext|>", "<|end_of_text|>", "<EOT>", "_<EOT>", "[EOT]",
    "<｜end▁of▁sentence｜>", "<end_of_utterance>", "<|eom_id|>", "<|return|>", "<|call|>", "<|flush|>", "<|calls|>", "</s>",
    "[EOS]", "<eos>", "<turn|>", "<|tool_response>", "[e~[", "<|ifm|im_end|>", "<|fim_prefix|>", "<fim-prefix>", "<fim_prefix>",
    "<｜fim▁begin｜>", "<PRE>", "▁<PRE>", "<|code_prefix|>", "<|prefix|>", "<|plamo:fim_prefix|>", "<|fim_suffix|>", "<fim-suffix>",
    "<fim_suffix>", "<｜fim▁hole｜>", "<SUF>", "▁<SUF>", "<|code_suffix|>", "<|suffix|>", "<|plamo:fim_suffix|>", "<|fim_middle|>",
    "<fim-middle>", "<fim_middle>", "<｜fim▁end｜>", "<MID>", "▁<MID>", "<|code_middle|>", "<|middle|>", "<|plamo:fim_middle|>",
    "<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]", "<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>",
    "<|file_sep|>", "<|plamo:file_separator|>",
];

/// llama.cpp makes these plain user-defined tokens (matched in the text, not control) for gpt-oss.
const USER_DEFINED_BY_NAME: &[&str] = &["<|channel|>", "<|message|>", "<|start|>", "<|constrain|>"];

/// Why a tokenizer could not be built from the metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GgufTokenizerError {
    /// The file names a pre-tokenizer (or tokenizer model) this build has no regex for; the caller may fetch the
    /// original model's tokenizer.json instead (Java `GgufTokenizer.UnsupportedPreTokenizer`).
    UnsupportedPreTokenizer(String),
    /// Anything else (`IllegalArgumentException`).
    Invalid(String),
}

/// Java's name for the first variant, for readers coming from the Java code.
pub type UnsupportedPreTokenizer = GgufTokenizerError;

impl fmt::Display for GgufTokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GgufTokenizerError::UnsupportedPreTokenizer(m) | GgufTokenizerError::Invalid(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for GgufTokenizerError {}

impl From<Error> for GgufTokenizerError {
    fn from(e: Error) -> Self {
        GgufTokenizerError::Invalid(e.to_string())
    }
}

impl From<GgufTokenizerError> for Error {
    fn from(e: GgufTokenizerError) -> Self {
        Error::invalid(e.to_string())
    }
}

/// Typed access to the keys of a GGUF file's metadata that the tokenizer needs. Implemented by the GGUF reader of
/// `jllm-formats` (and by test doubles); absent keys give `None`.
pub trait GgufMetadata {
    fn string(&self, key: &str) -> Option<String>;
    fn strings(&self, key: &str) -> Option<Vec<String>>;
    fn longs(&self, key: &str) -> Option<Vec<i64>>;
    fn doubles(&self, key: &str) -> Option<Vec<f64>>;
    /// An integer value (any integer type), if the key holds one.
    fn long(&self, key: &str) -> Option<i64>;
    fn boolean(&self, key: &str) -> Option<bool>;
}

/// The tokenizer metadata of a GGUF file.
#[derive(Debug, Clone)]
pub struct GgufTokenizerSpec {
    /// `tokenizer.ggml.model` (`gpt2`, `llama`, `t5`)
    pub model: Option<String>,
    /// `tokenizer.ggml.pre`, `None` if absent
    pub pre: Option<String>,
    /// `tokenizer.ggml.tokens`
    pub tokens: Vec<String>,
    /// `tokenizer.ggml.token_type`, `None` if absent (all normal)
    pub types: Option<Vec<i64>>,
    /// `tokenizer.ggml.scores`, `None` if absent
    pub scores: Option<Vec<f64>>,
    /// `tokenizer.ggml.merges` ("left right" strings), `None` for SentencePiece
    pub merges: Option<Vec<String>>,
    /// `tokenizer.ggml.bos_token_id`, -1 if absent
    pub bos_id: i32,
    /// `tokenizer.ggml.eos_token_id`, -1 if absent
    pub eos_id: i32,
    /// `tokenizer.ggml.unknown_token_id`, -1 if absent
    pub unk_id: i32,
    /// `tokenizer.ggml.add_bos_token`, `None` if absent (then llama.cpp's default for the model: SentencePiece and the
    /// Llama 3 / Tekken pre-tokenizers add one, other BPE models do not)
    pub add_bos: Option<bool>,
    /// `tokenizer.ggml.add_space_prefix` (SentencePiece: the dummy prefix), default true
    pub add_space_prefix: bool,
    /// `tokenizer.ggml.precompiled_charsmap` (unigram: the SentencePiece normalization table), `None` if absent
    pub precompiled_charsmap: Option<Vec<u8>>,
    /// `tokenizer.ggml.remove_extra_whitespaces` (unigram), default false
    pub remove_extra_whitespaces: bool,
    /// `general.name`, `None` if absent (llama.cpp keys Phi-3's whitespace stripping on it)
    pub general_name: Option<String>,
    /// `tokenizer.ggml.add_eos_token`, `None` if absent
    pub add_eos: Option<bool>,
}

impl Default for GgufTokenizerSpec {
    fn default() -> Self {
        GgufTokenizerSpec {
            model: None,
            pre: None,
            tokens: Vec::new(),
            types: None,
            scores: None,
            merges: None,
            bos_id: -1,
            eos_id: -1,
            unk_id: -1,
            add_bos: None,
            add_space_prefix: true,
            precompiled_charsmap: None,
            remove_extra_whitespaces: false,
            general_name: None,
            add_eos: None,
        }
    }
}

impl GgufTokenizerSpec {
    /// `GgufModel.tokenizer(file)`'s reading of the keys. `None` when the file has no `tokenizer.ggml.tokens`.
    pub fn from_metadata(m: &dyn GgufMetadata) -> Option<GgufTokenizerSpec> {
        let tokens = m.strings("tokenizer.ggml.tokens")?;
        let id = |k: &str| m.long(k).map_or(-1, |v| v as i32);
        Some(GgufTokenizerSpec {
            model: m.string("tokenizer.ggml.model"),
            pre: m.string("tokenizer.ggml.pre"),
            tokens,
            types: m.longs("tokenizer.ggml.token_type"),
            scores: m.doubles("tokenizer.ggml.scores"),
            merges: m.strings("tokenizer.ggml.merges"),
            bos_id: id("tokenizer.ggml.bos_token_id"),
            eos_id: id("tokenizer.ggml.eos_token_id"),
            unk_id: id("tokenizer.ggml.unknown_token_id"),
            add_bos: m.boolean("tokenizer.ggml.add_bos_token"),
            add_space_prefix: m.boolean("tokenizer.ggml.add_space_prefix").unwrap_or(true),
            precompiled_charsmap: m.longs("tokenizer.ggml.precompiled_charsmap").map(|v| v.into_iter().map(|b| b as u8).collect()),
            remove_extra_whitespaces: m.boolean("tokenizer.ggml.remove_extra_whitespaces").unwrap_or(false),
            general_name: m.string("general.name"),
            add_eos: m.boolean("tokenizer.ggml.add_eos_token"),
        })
    }

    fn model_name(&self) -> &str {
        self.model.as_deref().unwrap_or("")
    }

    fn token_type(&self, id: usize) -> i64 {
        match &self.types {
            Some(t) if id < t.len() => t[id],
            _ => NORMAL,
        }
    }

    fn name(&self, id: i32) -> Option<&str> {
        if id >= 0 { self.tokens.get(id as usize).map(String::as_str) } else { None }
    }
}

/// `GgufTokenizer.build(spec)`.
pub fn build(s: &GgufTokenizerSpec) -> Result<Tokenizer, GgufTokenizerError> {
    if s.tokens.is_empty() {
        return Err(GgufTokenizerError::Invalid("the GGUF file has no tokenizer.ggml.tokens".into()));
    }
    match s.model_name() {
        "gpt2" => byte_level(s),
        "llama" => sentence_piece(s),
        "t5" => unigram(s),
        m @ ("gemma4" | "sarvam-moe" | "mmbert" | "whitespace") => Err(GgufTokenizerError::UnsupportedPreTokenizer(format!(
            "the tokenizer.ggml.model '{m}' (an SPM-style BPE) cannot be rebuilt from the GGUF file; the original repository's tokenizer.json is needed"
        ))),
        _ => Err(GgufTokenizerError::Invalid(format!(
            "unsupported tokenizer.ggml.model '{}' (supported: gpt2, llama, t5)",
            s.model.as_deref().unwrap_or("null")
        ))),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Vocab,
    Special,
    User,
}

/// What llama.cpp makes of the token: found in the text as a control token, as a user-defined one, or not at all.
fn kind(s: &GgufTokenizerSpec, id: usize) -> Kind {
    let t = s.tokens[id].as_str();
    let mut k = match s.token_type(id) {
        CONTROL | UNKNOWN => Kind::Special,
        USER_DEFINED => Kind::User,
        _ => Kind::Vocab,
    };
    if CONTROL_BY_NAME.contains(&t) {
        k = Kind::Special;
    }
    if USER_DEFINED_BY_NAME.contains(&t) {
        k = Kind::User;
    }
    k
}

/// Phi-3 files: the special tokens swallow the whitespace after them (`LLAMA_TOKEN_ATTR_RSTRIP`).
fn rstrips(s: &GgufTokenizerSpec, id: usize, k: Kind) -> bool {
    if k == Kind::Vocab {
        return false;
    }
    let Some(name) = &s.general_name else { return false };
    let n = name.to_lowercase();
    if !n.contains("phi-3") && !n.contains("phi3") {
        return false;
    }
    let t = s.tokens[id].as_str();
    t != "<unk>" && t != "<s>" && t != "<|endoftext|>"
}

/// Whether the model adds a BOS to a prompt when the file does not say: SentencePiece does, byte-level BPE only for the
/// pre-tokenizers of the Llama 3 and Tekken families (llama.cpp's `add_bos = true` defaults).
fn default_add_bos(s: &GgufTokenizerSpec) -> bool {
    match s.model_name() {
        "llama" => true,
        "gpt2" => gguf_pre::get(s.pre.as_deref()).is_some_and(|e| e.add_bos),
        _ => false,
    }
}

fn config(s: &GgufTokenizerSpec) -> Value {
    let spm = s.model_name() == "llama";
    let bos = if s.bos_id >= 0 { s.bos_id } else if spm { 1 } else { -1 };
    let eos = if s.eos_id >= 0 { s.eos_id } else if spm { 2 } else { -1 };
    obj(vec![
        ("bos_token", s.name(bos).map_or(Value::Null, Value::from)),
        ("eos_token", s.name(eos).map_or(Value::Null, Value::from)),
        ("add_bos_token", Value::Bool(s.add_bos.unwrap_or_else(|| default_add_bos(s)))),
    ])
}

fn obj(pairs: Vec<(&str, Value)>) -> Value {
    Value::Object(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect::<IndexMap<_, _>>())
}

fn added_token(id: usize, content: &str, special: bool, rstrip: bool) -> Value {
    obj(vec![
        ("id", Value::Long(id as i64)),
        ("content", Value::from(content)),
        ("special", Value::Bool(special)),
        ("lstrip", Value::Bool(false)),
        ("rstrip", Value::Bool(rstrip)),
        ("normalized", Value::Bool(false)),
        ("single_word", Value::Bool(false)),
    ])
}

// ------------------------------------------------------------------ gpt2

fn byte_level(s: &GgufTokenizerSpec) -> Result<Tokenizer, GgufTokenizerError> {
    let Some(pre) = gguf_pre::get(s.pre.as_deref()) else {
        return Err(GgufTokenizerError::UnsupportedPreTokenizer(format!(
            "tokenizer.ggml.pre '{}' has no pre-tokenizer in this build (known: {})",
            s.pre.as_deref().unwrap_or("null"),
            gguf_pre::names().into_iter().collect::<Vec<_>>().join(", ")
        )));
    };
    let Some(merge_strings) = &s.merges else {
        return Err(GgufTokenizerError::Invalid("the GGUF file has no tokenizer.ggml.merges for its gpt2 tokenizer".into()));
    };
    let mut vocab: IndexMap<String, Value> = IndexMap::new();
    let mut added: Vec<Value> = Vec::new();
    for id in 0..s.tokens.len() {
        let t = s.tokens[id].as_str();
        let k = kind(s, id);
        match k {
            Kind::Special => added.push(added_token(id, t, true, rstrips(s, id, k))),
            Kind::User => added.push(added_token(id, t, false, rstrips(s, id, k))),
            Kind::Vocab => {
                vocab.entry(t.to_string()).or_insert(Value::Long(id as i64));
            }
        }
    }
    let merges: Vec<Value> = merge_strings.iter().map(|m| Value::from(m.as_str())).collect();
    let model = obj(vec![
        ("type", Value::from("BPE")),
        ("unk_token", Value::Null),
        ("fuse_unk", Value::Bool(false)),
        ("byte_fallback", Value::Bool(false)),
        ("ignore_merges", Value::Bool(pre.ignore_merges)),
        ("vocab", Value::Object(vocab)),
        ("merges", Value::Array(merges)),
    ]);
    // the regexes one after the other, each cutting the pieces the previous one left (llama.cpp: unicode_regex_split)
    let mut stages: Vec<Value> = pre
        .java_regexes()
        .into_iter()
        .map(|regex| {
            obj(vec![
                ("type", Value::from("Split")),
                ("pattern", obj(vec![("Regex", Value::from(regex))])),
                ("behavior", Value::from("Isolated")),
                ("invert", Value::Bool(false)),
            ])
        })
        .collect();
    stages.push(obj(vec![
        ("type", Value::from("ByteLevel")),
        ("add_prefix_space", Value::Bool(false)),
        ("trim_offsets", Value::Bool(false)),
        ("use_regex", Value::Bool(false)),
    ]));
    let json = obj(vec![
        ("model", model),
        ("added_tokens", Value::Array(added)),
        ("strip_ascii_whitespace", Value::Bool(true)),
        ("pre_tokenizer", obj(vec![("type", Value::from("Sequence")), ("pretokenizers", Value::Array(stages))])),
        (
            "decoder",
            obj(vec![
                ("type", Value::from("ByteLevel")),
                ("add_prefix_space", Value::Bool(false)),
                ("trim_offsets", Value::Bool(false)),
                ("use_regex", Value::Bool(false)),
            ]),
        ),
    ]);
    Ok(Tokenizer::from_value(&json, Some(&config(s)))?)
}

// ------------------------------------------------------------------ unigram (t5)

fn unigram(s: &GgufTokenizerSpec) -> Result<Tokenizer, GgufTokenizerError> {
    let n = s.tokens.len();
    let scores = match &s.scores {
        Some(sc) if sc.len() >= n => sc,
        _ => return Err(GgufTokenizerError::Invalid("the GGUF file has no tokenizer.ggml.scores for its unigram tokenizer".into())),
    };
    let mut vocab: Vec<Value> = Vec::with_capacity(n);
    let mut added: Vec<Value> = Vec::new();
    let mut unk = s.unk_id as i64;
    let mut bytes = false;
    for id in 0..n {
        let t = s.tokens[id].as_str();
        vocab.push(Value::Array(vec![Value::from(t), Value::Double(scores[id])]));
        match s.token_type(id) {
            UNKNOWN => {
                added.push(added_token(id, t, true, false));
                if unk < 0 {
                    unk = id as i64;
                }
            }
            CONTROL => added.push(added_token(id, t, true, false)),
            USER_DEFINED => added.push(added_token(id, t, false, false)),
            BYTE => bytes = true,
            _ => {}
        }
    }
    let model = obj(vec![
        ("type", Value::from("Unigram")),
        ("unk_id", if unk < 0 { Value::Null } else { Value::Long(unk) }),
        ("byte_fallback", Value::Bool(bytes)),
        ("vocab", Value::Array(vocab)),
    ]);
    // what the Hugging Face conversion of a T5-style SentencePiece model writes: the charsmap as a Precompiled
    // normalizer; extra whitespace removed by splitting on it; Metaspace with the dummy prefix
    let scheme = if s.add_space_prefix { "always" } else { "never" };
    let metaspace = obj(vec![
        ("type", Value::from("Metaspace")),
        ("replacement", Value::from("▁")),
        ("prepend_scheme", Value::from(scheme)),
        ("split", Value::Bool(true)),
    ]);
    let pre = if s.remove_extra_whitespaces {
        obj(vec![
            ("type", Value::from("Sequence")),
            ("pretokenizers", Value::Array(vec![obj(vec![("type", Value::from("WhitespaceSplit"))]), metaspace])),
        ])
    } else {
        metaspace
    };
    let mut json = obj(vec![
        ("model", model),
        ("added_tokens", Value::Array(added)),
        ("pre_tokenizer", pre),
        (
            "decoder",
            obj(vec![
                ("type", Value::from("Metaspace")),
                ("replacement", Value::from("▁")),
                ("prepend_scheme", Value::from(scheme)),
                ("split", Value::Bool(true)),
            ]),
        ),
    ]);
    if let Some(cm) = s.precompiled_charsmap.as_ref().filter(|c| !c.is_empty()) {
        use base64::Engine;
        let b64 = base64::engine::general_purpose::STANDARD.encode(cm);
        if let Value::Object(m) = &mut json {
            m.insert(
                "normalizer".into(),
                obj(vec![("type", Value::from("Precompiled")), ("precompiled_charsmap", Value::from(b64))]),
            );
        }
    }
    Ok(Tokenizer::from_value(&json, Some(&config(s)))?)
}

// ------------------------------------------------------------------ SentencePiece

fn sentence_piece(s: &GgufTokenizerSpec) -> Result<Tokenizer, GgufTokenizerError> {
    let n = s.tokens.len();
    let mut vocab: IndexMap<String, Value> = IndexMap::new();
    let mut added: Vec<Value> = Vec::new();
    let mut all_tokens: Vec<Value> = Vec::with_capacity(n);
    let mut all_scores: Vec<Value> = Vec::with_capacity(n);
    let mut unk: Option<String> = None;
    let mut seen: HashSet<&str> = HashSet::new();
    for id in 0..n {
        let t = s.tokens[id].as_str();
        let k = kind(s, id);
        // llama.cpp lets every token take part in the merges; the control tokens do not here: they are found in the text
        // before the merges run, and text that merely spells one (untrusted chat content) must stay text
        all_tokens.push(if k == Kind::Special { Value::Null } else { Value::from(t) });
        all_scores.push(Value::Double(match &s.scores {
            Some(sc) if id < sc.len() => sc[id],
            _ => 0.0,
        }));
        match k {
            Kind::Special => {
                added.push(added_token(id, t, true, rstrips(s, id, k)));
                if s.token_type(id) == UNKNOWN {
                    unk = Some(t.to_string());
                }
            }
            Kind::User => added.push(added_token(id, t, false, rstrips(s, id, k))),
            Kind::Vocab => {
                vocab.entry(t.to_string()).or_insert(Value::Long(id as i64));
                seen.insert(t);
            }
        }
    }
    if unk.is_none() && s.unk_id < 0 && n > 0 && s.token_type(0) == UNKNOWN {
        unk = Some(s.tokens[0].clone());
    }
    let model = obj(vec![
        ("type", Value::from("LlamaSpm")),
        ("unk_token", unk.map_or(Value::Null, Value::from)),
        ("fuse_unk", Value::Bool(true)),
        ("byte_fallback", Value::Bool(true)),
        ("ignore_merges", Value::Bool(false)),
        ("vocab", Value::Object(vocab)),
        ("spm_tokens", Value::Array(all_tokens)),
        ("spm_scores", Value::Array(all_scores)),
    ]);
    // SentencePiece's normalization as llama.cpp does it: a space in front of the text (and of the text after every
    // special token) when add_space_prefix, even if the text starts with a space itself, then every space becomes U+2581
    // -- a normalizer, not Metaspace (which does not prepend when the text already starts with a space)
    let mut norms: Vec<Value> = Vec::new();
    if s.add_space_prefix {
        norms.push(obj(vec![("type", Value::from("Prepend")), ("prepend", Value::from("▁"))]));
    }
    norms.push(obj(vec![
        ("type", Value::from("Replace")),
        ("pattern", obj(vec![("String", Value::from(" "))])),
        ("content", Value::from("▁")),
    ]));
    let json = obj(vec![
        ("model", model),
        ("added_tokens", Value::Array(added)),
        ("strip_ascii_whitespace", Value::Bool(true)),
        ("normalizer", obj(vec![("type", Value::from("Sequence")), ("normalizers", Value::Array(norms))])),
        (
            "decoder",
            obj(vec![
                ("type", Value::from("Sequence")),
                (
                    "decoders",
                    Value::Array(vec![
                        obj(vec![
                            ("type", Value::from("Replace")),
                            ("pattern", obj(vec![("String", Value::from("▁"))])),
                            ("content", Value::from(" ")),
                        ]),
                        obj(vec![("type", Value::from("ByteFallback"))]),
                        obj(vec![("type", Value::from("Fuse"))]),
                        obj(vec![
                            ("type", Value::from("Strip")),
                            ("content", Value::from(" ")),
                            ("start", Value::Long(if s.add_space_prefix { 1 } else { 0 })),
                            ("stop", Value::Long(0)),
                        ]),
                    ]),
                ),
            ]),
        ),
    ]);
    Ok(Tokenizer::from_value(&json, Some(&config(s)))?)
}

impl GgufMetadata for jllm_formats::GgufFile {
    fn string(&self, key: &str) -> Option<String> {
        self.get(key).and_then(jllm_formats::MetaValue::as_str).map(str::to_string)
    }

    fn strings(&self, key: &str) -> Option<Vec<String>> {
        jllm_formats::GgufFile::strings(self, key).map(<[String]>::to_vec)
    }

    fn longs(&self, key: &str) -> Option<Vec<i64>> {
        jllm_formats::GgufFile::longs(self, key).map(<[i64]>::to_vec)
    }

    fn doubles(&self, key: &str) -> Option<Vec<f64>> {
        jllm_formats::GgufFile::doubles(self, key).map(<[f64]>::to_vec)
    }

    fn long(&self, key: &str) -> Option<i64> {
        self.get(key).and_then(jllm_formats::MetaValue::as_long)
    }

    fn boolean(&self, key: &str) -> Option<bool> {
        self.get(key).and_then(jllm_formats::MetaValue::as_bool)
    }
}

/// `GgufModel.tokenizer(file)`: the tokenizer described by the `tokenizer.ggml.*` keys of any GGUF file (also a
/// vocabulary-only one). An unknown `tokenizer.ggml.pre` is [`GgufTokenizerError::UnsupportedPreTokenizer`], so the
/// caller can fetch the original model's tokenizer.json instead; any other trouble is `Invalid` with Java's wording.
pub fn from_gguf(file: &dyn GgufMetadata) -> Result<Tokenizer, GgufTokenizerError> {
    let spec = GgufTokenizerSpec::from_metadata(file)
        .ok_or_else(|| GgufTokenizerError::Invalid("the GGUF file has no tokenizer.ggml.tokens".into()))?;
    build(&spec).map_err(|e| match e {
        GgufTokenizerError::Invalid(m) => GgufTokenizerError::Invalid(format!("cannot build the tokenizer of the GGUF file: {m}")),
        other => other,
    })
}
