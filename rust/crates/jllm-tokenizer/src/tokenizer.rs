//! Port of `tokenizer/Tokenizer.java`: a tokenizer that reads a Hugging Face `tokenizer.json`.
//!
//! The model families the engine runs all use BPE, in two flavours:
//!
//! * **byte-level** (GPT-2 / Qwen / Llama 3 / Phi-4 / GLM / DeepSeek / GPT-NeoX): split on added tokens, normalize,
//!   regex pre-tokenize, map bytes to the GPT-2 printable alphabet, apply merges by rank;
//! * **SentencePiece style** (Mistral, Gemma, Phi-3): split on added tokens, normalize and/or Metaspace (spaces become
//!   `U+2581`), start from Unicode characters, unknown characters fall back to `<0xXX>` byte tokens, apply merges by
//!   rank.
//!
//! Two more model types are read so that other tokenizers load too (encoders, embedding models): **Unigram**
//! (SentencePiece unigram: T5, ALBERT, XLM-R; Viterbi segmentation, see [`crate::unigram`]) and **WordPiece** (BERT:
//! greedy longest-match-first with `##` continuations). A BPE `dropout` is ignored with a note on stderr.
//!
//! Unknown constructs fail loudly (`Error::InvalidArgument`) rather than silently tokenizing differently; the list of
//! what is not supported is in `Tokenizer.java` and in `rust/docs/03-tokenizer.md`.
//!
//! Token ids are `i32` as in Java: `-1` is "none" and [`IMAGE_MARK`] (`-2`) is the pseudo id of a picture.

use crate::added_trie::AddedTokenTrie;
use crate::javatext::decode_utf8;
use crate::jsonx::{as_obj, list, number, obj, opt_str};
use crate::long_map::{LongLongMap, MISSING};
use crate::normalizers::Normalizer;
use crate::pretokenizers::Chain;
use crate::spm_greedy::SpmGreedy;
use crate::unigram::Unigram;
use jllm_base::{json, Error, Result, Value};
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::cmp::Reverse;
use std::path::Path;
use std::sync::{Arc, RwLock};

/// A message text can carry pictures: each U+FFFC (the "object replacement character") written as a control piece by
/// the chat template becomes the pseudo id [`IMAGE_MARK`] in the ids a [`SequenceEncoder`] produces, which the vision
/// layer then replaces by the picture's tokens. Never a vocabulary id.
pub const IMAGE_MARK_TEXT: &str = "\u{FFFC}";
pub const IMAGE_MARK: i32 = -2;

/// Qwen2/3 pre-tokenizer, used only when a byte-level tokenizer.json carries no pre-tokenizer at all.
const DEFAULT_SPLIT: &str = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

// Piece cache policy. The result of the merge loop is memoized per pre-tokenizer piece (" the", ",", "\n" recur
// constantly; a chat prompt is mostly hits). The cache is shared by all threads, fills on first use and is never
// evicted or cleared: once CACHE_LIMIT entries are present new pieces are computed but not stored. Only pieces of at
// most CACHE_MAX_PIECE_BYTES UTF-8 bytes are stored, so a request made of unusual long runs cannot fill the heap: the
// worst case is about 100 000 entries of a <=64-byte key plus a <=64-entry id array, tens of MB.
const CACHE_LIMIT: usize = 100_000;
const CACHE_MAX_PIECE_BYTES: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ModelType {
    Bpe,
    Unigram,
    WordPiece,
    Spm,
}

/// How the decoder glues tokens when the first token is treated differently from the others: not at all (byte
/// concatenation), the `WordPiece` decoder (a `##` piece is glued to the previous token, any other token gets a space
/// in front), or no decoder at all for a Unigram / WordPiece model (the reference then joins the token strings with
/// spaces).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Join {
    None,
    WordPiece,
    Space,
}

pub struct Tokenizer {
    vocab: HashMap<String, i32>,
    id_to_bytes: Vec<Vec<u8>>,
    id_to_string: Vec<Option<String>>,
    /// key = (left id << 32 | right id), value = (rank << 32 | merged id).
    merges: LongLongMap,
    added_tokens: HashMap<String, i32>,
    special_ids: HashSet<i32>,
    lstrip_ids: HashSet<i32>,
    rstrip_ids: HashSet<i32>,
    strip_ascii: bool,
    added_trie: Option<AddedTokenTrie>,
    normalizer: Option<Normalizer>,
    pre_tokenizer: Chain,
    byte_level: bool,
    byte_fallback: bool,
    fuse_unk: bool,
    unk_id: i32,
    byte_token_ids: [i32; 256],
    strip_on_decode: usize,
    /// A Metaspace decoder with a prefix: every `▁` of the first decoded token is dropped.
    metaspace_decoder: bool,
    bos_id: i32,
    eos_id: i32,
    add_bos: bool,
    ignore_merges: bool,
    byte_to_char: [char; 256],
    char_to_byte: [i32; 512],
    byte_char_ids: [i32; 256],
    cache: RwLock<HashMap<String, Arc<[i32]>>>,
    model_type: ModelType,
    unigram: Option<Unigram>,
    spm: Option<SpmGreedy>,
    wp_prefix: String,
    wp_max_chars: usize,
    join: Join,
    decode_prefix: String,
    decode_cleanup: bool,
}

/// Which added tokens the content path may match.
#[derive(Clone)]
enum Allowed {
    /// Everything (control strings written by the template).
    Any,
    /// Everything but the tokens flagged `special` and the given extra ids (the format's protected tokens).
    Content(Option<HashSet<i32>>),
}

impl Tokenizer {
    // ------------------------------------------------------------------ construction

    /// `Tokenizer.load(path)`: reads `tokenizer.json` and the `tokenizer_config.json` next to it, if any.
    pub fn load(tokenizer_json: &Path) -> Result<Tokenizer> {
        let cfg = tokenizer_json.with_file_name("tokenizer_config.json");
        let text = std::fs::read_to_string(tokenizer_json)?;
        let cfg_text = if cfg.is_file() { Some(std::fs::read_to_string(&cfg)?) } else { None };
        Tokenizer::from_json(&text, cfg_text.as_deref())
    }

    /// `Tokenizer.fromJson(tokenizerJson, tokenizerConfigJson)`: the sibling `tokenizer_config.json` (may be `None`)
    /// supplies the bos/eos tokens and `add_bos_token`.
    pub fn from_json(tokenizer_json: &str, tokenizer_config_json: Option<&str>) -> Result<Tokenizer> {
        let config = match tokenizer_config_json {
            Some(c) => match json::parse(c) {
                Ok(v @ Value::Object(_)) => Some(v),
                Ok(_) => {
                    return Err(Error::invalid(
                        "tokenizer_config.json is not a JSON object: JSON value is not an object",
                    ))
                }
                Err(e) => return Err(Error::invalid(format!("tokenizer_config.json is not a JSON object: {e}"))),
            },
            None => None,
        };
        let v = json::parse(tokenizer_json)?;
        if !matches!(v, Value::Object(_)) {
            return Err(Error::invalid("JSON value is not an object"));
        }
        Tokenizer::from_value(&v, config.as_ref())
    }

    /// `Tokenizer.fromMaps`: from an already parsed `tokenizer.json` object and optional `tokenizer_config.json` keys
    /// (`bos_token`, `eos_token`, `add_bos_token`); see `GgufTokenizer`.
    pub fn from_value(json: &Value, config: Option<&Value>) -> Result<Tokenizer> {
        let model = obj(json, "model")
            .ok_or_else(|| Error::invalid("tokenizer.json has no \"model\" object"))?;
        let model_type = model_type(model)?;
        let strip_ascii = json.bool("strip_ascii_whitespace", false);
        let ignore_merges = model.bool("ignore_merges", false);
        let byte_fallback = model.bool("byte_fallback", false);
        let fuse_unk = model.bool("fuse_unk", false);
        if model_type == ModelType::Bpe {
            for flag in ["continuing_subword_prefix", "end_of_word_suffix"] {
                let v = model.str(flag, "");
                if !v.is_empty() {
                    return Err(Error::invalid(format!(
                        "unsupported BPE model option {flag}={} (BPE with WordPiece-style affixes is not implemented)",
                        json::write(&Value::Str(v.to_string()))
                    )));
                }
            }
            // The reference skips each merge with this probability at encode time, which makes the ids random; that is
            // a training-time regularization, so inference encodes deterministically (dropout 0).
            if let Some(d) = number(model, "dropout") {
                if d != 0.0 {
                    eprintln!("tokenizer: ignoring BPE dropout={d} (encoding is deterministic)");
                }
            }
        }
        let wp_prefix = model.str("continuing_subword_prefix", "##").to_string();
        let wp_max_chars = model.num("max_input_chars_per_word", 100).max(0) as usize;

        let mut vocab: HashMap<String, i32> = HashMap::new();
        let mut max_id: i64 = -1;
        let mut pieces: Vec<String> = Vec::new();
        let mut scores: Vec<f64> = Vec::new();
        if model_type == ModelType::Unigram {
            let v = list(model, "vocab")
                .ok_or_else(|| Error::invalid("tokenizer.json Unigram model has no \"vocab\" list"))?;
            for (id, entry) in v.iter().enumerate() {
                let ok = match entry {
                    Value::Array(pair) if pair.len() == 2 => match (&pair[0], &pair[1]) {
                        (Value::Str(p), n @ (Value::Long(_) | Value::Double(_) | Value::Float(_))) => {
                            pieces.push(p.clone());
                            scores.push(n.as_f64().unwrap_or(0.0));
                            // a duplicate piece resolves to its last id, like the reference
                            vocab.insert(p.clone(), id as i32);
                            true
                        }
                        _ => false,
                    },
                    _ => false,
                };
                if !ok {
                    return Err(Error::invalid(format!(
                        "Unigram vocab entry #{id} {} is not [piece, score]",
                        json::write(entry)
                    )));
                }
            }
            max_id = v.len() as i64 - 1;
        } else {
            let v = model
                .map("vocab")
                .ok_or_else(|| Error::invalid("tokenizer.json model has no \"vocab\" object"))?;
            for (k, val) in v {
                let id = match val {
                    Value::Long(n) => Some(*n),
                    Value::Double(d) => Some(*d as i64),
                    Value::Float(f) => Some(*f as i64),
                    _ => None,
                };
                match id {
                    Some(n) if (0..=i64::from(i32::MAX)).contains(&n) => {
                        vocab.insert(k.clone(), n as i32);
                        max_id = max_id.max(n);
                    }
                    _ => {
                        return Err(Error::invalid(format!(
                            "vocab entry {} has invalid id {}",
                            json::write(&Value::Str(k.clone())),
                            display_java(val)
                        )))
                    }
                }
            }
        }

        let merge_list = if model_type == ModelType::Bpe { list(model, "merges") } else { None };
        let mut merges = LongLongMap::new(merge_list.map_or(16, |m| m.len()));
        if let Some(ml) = merge_list {
            for (rank, m) in ml.iter().enumerate() {
                let (a, b): (&str, &str) = match m {
                    Value::Str(s) => {
                        // legacy "a b" format
                        let sp = s.find(' ');
                        match sp {
                            Some(sp) if sp > 0 && sp < s.len() - 1 => (&s[..sp], &s[sp + 1..]),
                            _ => {
                                return Err(Error::invalid(format!(
                                    "merge #{rank} {} is not of the form \"left right\"",
                                    json::write(m)
                                )))
                            }
                        }
                    }
                    Value::Array(pair) if pair.len() == 2 && matches!((&pair[0], &pair[1]), (Value::Str(_), Value::Str(_))) => {
                        (pair[0].as_str().unwrap(), pair[1].as_str().unwrap())
                    }
                    _ => {
                        return Err(Error::invalid(format!(
                            "merge #{rank} {} is neither \"left right\" nor [\"left\", \"right\"]",
                            json::write(m)
                        )))
                    }
                };
                let ia = vocab.get(a);
                let ib = vocab.get(b);
                let mut joined = String::with_capacity(a.len() + b.len());
                joined.push_str(a);
                joined.push_str(b);
                let merged = vocab.get(&joined);
                if let (Some(&ia), Some(&ib), Some(&merged)) = (ia, ib, merged) {
                    merges.put_if_absent(pair_key(ia, ib), ((rank as i64) << 32) | i64::from(merged));
                }
            }
        }

        let mut added_tokens: HashMap<String, i32> = HashMap::new();
        let mut special_ids = HashSet::new();
        let mut lstrip_ids = HashSet::new();
        let mut rstrip_ids = HashSet::new();
        if let Some(added) = list(json, "added_tokens") {
            for o in added {
                let id = o.num("id", -1) as i32;
                let Some(content) = opt_str(o, "content") else { continue };
                if id < 0 {
                    continue;
                }
                added_tokens.insert(content.to_string(), id);
                if o.bool("special", false) {
                    special_ids.insert(id);
                }
                if o.bool("lstrip", false) {
                    lstrip_ids.insert(id);
                }
                if o.bool("rstrip", false) {
                    rstrip_ids.insert(id);
                }
                max_id = max_id.max(i64::from(id));
            }
        }

        // ---- pipeline stages
        let normalizer_node = obj(json, "normalizer");
        let pre_node = obj(json, "pre_tokenizer");
        let decoder_node = obj(json, "decoder");
        let normalizer = Normalizer::build(normalizer_node)?;
        let mut pre = Chain::build(pre_node)?;
        let sp_signal = pre.metaspace
            || byte_fallback
            || contains_type(decoder_node, "Replace")
            || contains_type(decoder_node, "Metaspace")
            || contains_type(decoder_node, "ByteFallback")
            || contains_type(normalizer_node, "Replace")
            || contains_type(normalizer_node, "Prepend");
        // tokenizers with no hints at all keep the historical byte-level default; Unigram / WordPiece never are
        let byte_level = model_type == ModelType::Bpe && (pre.byte_level || !sp_signal);
        if byte_level && pre_node.is_none() {
            // no pre-tokenizer at all: the historical default, Qwen's regex
            pre = Chain::from_regex_splits(&[DEFAULT_SPLIT.to_string()])?;
        }
        let decoder_type = decoder_node.and_then(|d| opt_str(d, "type"));
        let (join, decode_prefix, decode_cleanup) = if decoder_type == Some("WordPiece") {
            let d = decoder_node.unwrap();
            (Join::WordPiece, d.str("prefix", "##").to_string(), d.bool("cleanup", true))
        } else {
            validate_decoder(decoder_node, false)?;
            let j = if decoder_node.is_none() && model_type != ModelType::Bpe { Join::Space } else { Join::None };
            (j, String::new(), false)
        };
        validate_post_processor(obj(json, "post_processor"))?;
        let strip_on_decode = decode_strip(decoder_node);
        let metaspace_decoder = metaspace_prefix_decoder(decoder_node);

        // GPT-2 byte <-> unicode table
        let (byte_to_char, char_to_byte) = byte_mapping();

        let mut tok = Tokenizer {
            vocab,
            id_to_bytes: Vec::new(),
            id_to_string: Vec::new(),
            merges,
            added_tokens,
            special_ids,
            lstrip_ids,
            rstrip_ids,
            strip_ascii,
            added_trie: None,
            normalizer,
            pre_tokenizer: pre,
            byte_level,
            byte_fallback,
            fuse_unk,
            unk_id: -1,
            byte_token_ids: [-1; 256],
            strip_on_decode,
            metaspace_decoder,
            bos_id: -1,
            eos_id: -1,
            add_bos: false,
            ignore_merges,
            byte_to_char,
            char_to_byte,
            byte_char_ids: [-1; 256],
            cache: RwLock::new(HashMap::new()),
            model_type,
            unigram: None,
            spm: None,
            wp_prefix,
            wp_max_chars,
            join,
            decode_prefix,
            decode_cleanup,
        };

        // ---- id tables
        let n = (max_id + 1) as usize;
        let mut id_to_bytes: Vec<Vec<u8>> = vec![Vec::new(); n];
        let mut id_to_string: Vec<Option<String>> = vec![None; n];
        for (k, &id) in &tok.vocab {
            id_to_string[id as usize] = Some(k.clone());
            id_to_bytes[id as usize] = if tok.join != Join::None {
                tok.joined_bytes(k, false)
            } else if tok.byte_level {
                tok.decode_byte_level(k)
            } else {
                tok.decode_sentence_piece(k)
            };
        }
        for (k, &id) in &tok.added_tokens {
            id_to_string[id as usize] = Some(k.clone());
            id_to_bytes[id as usize] = if tok.join != Join::None {
                tok.joined_bytes(k, false)
            } else if tok.byte_level {
                k.as_bytes().to_vec()
            } else {
                tok.decode_sentence_piece(k)
            };
        }
        tok.id_to_bytes = id_to_bytes;
        tok.id_to_string = id_to_string;
        if tok.byte_level {
            // Some vocabularies (GPT-NeoX) lack the symbols of bytes that never occur in UTF-8 (0xC0, 0xF5..); like the
            // reference, such bytes are dropped. A vocabulary with most of them missing is not byte-level.
            let mut missing = -1i32;
            let mut present = 0;
            for b in 0..256usize {
                match tok.vocab.get(tok.byte_to_char[b].to_string().as_str()) {
                    Some(&id) => {
                        tok.byte_char_ids[b] = id;
                        present += 1;
                    }
                    None => {
                        tok.byte_char_ids[b] = -1;
                        missing = b as i32;
                    }
                }
            }
            if present < 128 {
                return Err(Error::invalid(format!("vocab is missing byte-level symbol for byte {missing}")));
            }
        }
        for b in 0..256usize {
            tok.byte_token_ids[b] = tok.vocab.get(&format!("<0x{b:02X}>")).copied().unwrap_or(-1);
        }

        // the model's unk_token (Mistral, Gemma, Phi-3) or, when the model names none, the one of
        // tokenizer_config.json (Mamba / GPT-NeoX: <|endoftext|>)
        if model_type == ModelType::Unigram {
            // Unigram names it by id
            let u: i64 = number(model, "unk_id").map_or(-1, |d| d as i64);
            if u >= pieces.len() as i64 {
                return Err(Error::invalid(format!("Unigram unk_id {u} is outside the vocabulary")));
            }
            tok.unk_id = u as i32;
            tok.unigram = Some(Unigram::new(&pieces, scores, &tok.vocab, tok.unk_id));
        } else {
            let mut unk_token = opt_str(model, "unk_token").map(str::to_string);
            if unk_token.is_none() {
                if let Some(c) = config {
                    unk_token = special_name(c.get("unk_token"));
                }
            }
            tok.unk_id = unk_token.as_deref().and_then(|t| tok.token_id_or_none(t)).unwrap_or(-1);
            if model_type == ModelType::Spm {
                tok.spm = Some(SpmGreedy::from_json(model)?);
            }
        }

        // Leftmost-longest matching, so e.g. "<|im_start|>" wins over any shorter overlapping token.
        tok.added_trie = AddedTokenTrie::build(&tok.added_tokens);

        // ---- BOS / EOS: tokenizer_config.json (when available) wins over the post-processor template
        let tpl_bos = tok.find_template_bos(obj(json, "post_processor"));
        let cfg_bos = config.and_then(|c| special_name(c.get("bos_token"))).and_then(|t| tok.token_id_or_none(&t));
        let cfg_eos = config.and_then(|c| special_name(c.get("eos_token"))).and_then(|t| tok.token_id_or_none(&t));
        tok.bos_id = cfg_bos.unwrap_or(tpl_bos);
        tok.eos_id = cfg_eos.unwrap_or(-1);
        let cfg_add_bos = match config.and_then(|c| c.get("add_bos_token")) {
            Some(Value::Bool(b)) => *b,
            _ => tpl_bos >= 0,
        };
        tok.add_bos = cfg_add_bos && tok.bos_id >= 0;
        Ok(tok)
    }

    // ------------------------------------------------------------------ public API

    /// Encodes text; added/special tokens appearing literally in the text are mapped to their ids. No BOS is added; see
    /// [`add_bos_by_default`](Self::add_bos_by_default) and [`bos_id`](Self::bos_id).
    pub fn encode(&self, text: &str) -> Vec<i32> {
        self.encode_with(text, true)
    }

    /// `allow_special` false: special tokens written literally in the text are tokenized as ordinary characters (use
    /// this for untrusted content such as chat messages); non-special added tokens (`<think>`, `<tool_call>`, Mamba's
    /// whitespace runs) are still matched, exactly like the reference with `encode_special_tokens`.
    pub fn encode_with(&self, text: &str, allow_special: bool) -> Vec<i32> {
        let mut e = SequenceEncoder::new(self, Allowed::Content(None));
        if allow_special {
            e.special(text);
        } else {
            e.text(text);
        }
        e.into_ids()
    }

    /// Incremental encoder for text assembled from trusted control strings and untrusted content. The result is exactly
    /// that of encoding the concatenation in one go while treating only the control strings as able to contain special
    /// tokens: ordinary text between two special tokens is tokenized as one run (so pre-tokenization and merges never
    /// see an artificial boundary between a control string and a message), a Metaspace prefix is applied only at offset
    /// 0, and the whitespace swallowed by `lstrip` / `rstrip` tokens (Phi's `<|user|>`) is swallowed across pieces too.
    pub fn new_sequence(&self) -> SequenceEncoder<'_> {
        SequenceEncoder::new(self, Allowed::Content(None))
    }

    /// `protected_tokens`: added tokens that, although not flagged `special`, act as control markers of the chat format
    /// (DeepSeek's `<｜User｜>`) and so must not be matched in content.
    pub fn new_sequence_protected(&self, protected_tokens: &[String]) -> SequenceEncoder<'_> {
        SequenceEncoder::new(self, self.content_tokens(protected_tokens))
    }

    /// An encoder that continues after `prefix`: the ids a [`SequenceEncoder`] had produced when it reported a boundary
    /// with `prefix.len()` ids. Appending the rest of the pieces (the boundary's own piece from its offset on) then
    /// gives exactly the ids of encoding all pieces in one pass.
    pub fn resume_sequence(&self, protected_tokens: &[String], prefix: &[i32]) -> SequenceEncoder<'_> {
        assert!(!prefix.is_empty(), "a boundary always follows at least one token");
        let mut e = SequenceEncoder::new(self, self.content_tokens(protected_tokens));
        e.out.extend_from_slice(prefix);
        e.consumed = true;
        e
    }

    fn content_tokens(&self, protected_tokens: &[String]) -> Allowed {
        let ids: HashSet<i32> = protected_tokens.iter().filter_map(|t| self.added_tokens.get(t).copied()).collect();
        if ids.is_empty() { Allowed::Content(None) } else { Allowed::Content(Some(ids)) }
    }

    fn allowed(&self, a: &Allowed, id: i32) -> bool {
        match a {
            Allowed::Any => true,
            Allowed::Content(extra) => !self.special_ids.contains(&id) && extra.as_ref().is_none_or(|s| !s.contains(&id)),
        }
    }

    /// Raw bytes of a token (UTF-8 fragments; a multi-byte character may span several tokens).
    pub fn token_bytes(&self, id: i32) -> &[u8] {
        if id < 0 || id as usize >= self.id_to_bytes.len() {
            return &[];
        }
        &self.id_to_bytes[id as usize]
    }

    /// Bytes of a token at a given position of the output: with a `Metaspace` decoder that prepends a prefix, the
    /// reference drops every `▁` of the *first* token (not one space of the text), so `decode(["▁▁a", "▁b"])` is
    /// `"a b"`. Elsewhere identical to [`token_bytes`](Self::token_bytes).
    pub fn token_bytes_at(&self, id: i32, first: bool) -> Vec<u8> {
        let known = id >= 0 && (id as usize) < self.id_to_string.len() && self.id_to_string[id as usize].is_some();
        if !first || !known {
            return self.token_bytes(id).to_vec();
        }
        let s = self.id_to_string[id as usize].as_deref().unwrap();
        if self.join != Join::None {
            return self.joined_bytes(s, true);
        }
        if !self.metaspace_decoder {
            return self.token_bytes(id).to_vec();
        }
        self.decode_sentence_piece(&s.replace('▁', ""))
    }

    /// Concatenates the token bytes and decodes them as UTF-8. Special tokens are written out literally. For
    /// SentencePiece-style tokenizers whose decoder strips the leading space (Mistral, Phi-3) the first space is
    /// dropped, like the reference implementation.
    pub fn decode(&self, ids: &[i32]) -> String {
        let mut all: Vec<u8> = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            all.extend_from_slice(&self.token_bytes_at(id, i == 0));
        }
        let mut skip = 0;
        while skip < self.strip_on_decode && skip < all.len() && all[skip] == b' ' {
            skip += 1;
        }
        decode_utf8(&all[skip..])
    }

    /// Number of leading spaces the reference decoder removes from the decoded text (0 or 1 in practice).
    pub fn decode_strip_leading(&self) -> usize {
        self.strip_on_decode
    }

    /// The token's surface form in the vocabulary (byte-level alphabet), for debugging.
    pub fn token_string(&self, id: i32) -> Option<&str> {
        if id >= 0 { self.id_to_string.get(id as usize).and_then(|s| s.as_deref()) } else { None }
    }

    /// Id of a vocabulary or added token, or -1.
    pub fn token_id(&self, token: &str) -> i32 {
        self.token_id_or_none(token).unwrap_or(-1)
    }

    pub fn is_special(&self, id: i32) -> bool {
        self.special_ids.contains(&id)
    }

    /// One past the largest token id known to the tokenizer (may be smaller than the model's embedding rows).
    pub fn vocab_size(&self) -> usize {
        self.id_to_bytes.len()
    }

    /// True for GPT-2-style byte-level BPE, false for SentencePiece-style (Metaspace / byte fallback) BPE.
    pub fn is_byte_level(&self) -> bool {
        self.byte_level
    }

    /// Id of the beginning-of-sequence token, or -1 if the tokenizer defines none.
    pub fn bos_id(&self) -> i32 {
        self.bos_id
    }

    /// Id of the end-of-sequence token named by tokenizer_config.json, or -1.
    pub fn eos_id(&self) -> i32 {
        self.eos_id
    }

    /// Id of the unknown token, or -1.
    pub fn unk_id(&self) -> i32 {
        self.unk_id
    }

    /// Whether the tokenizer's post-processor / config asks for [`bos_id`](Self::bos_id) in front of a plain prompt.
    /// `encode` never adds it; the caller decides.
    pub fn add_bos_by_default(&self) -> bool {
        self.add_bos
    }

    /// The token to put in front of a plain (non-chat) prompt: `bos_id` when `add_bos_by_default`, else -1. This is the
    /// tokenizer's own answer (tokenizer_config.json `add_bos_token` / the post-processor template), so the engine need
    /// not guess from the model type. Chat prompts rendered by the chat template already contain their BOS and must not
    /// get another one.
    pub fn prompt_bos(&self) -> i32 {
        if self.add_bos { self.bos_id } else { -1 }
    }

    // ------------------------------------------------------------------ internals

    fn token_id_or_none(&self, token: &str) -> Option<i32> {
        self.added_tokens.get(token).or_else(|| self.vocab.get(token)).copied()
    }

    /// What lstrip / rstrip tokens swallow: Rust's `char::is_whitespace`, or, when tokenizer.json says
    /// `"strip_ascii_whitespace": true` (written for GGUF files: llama.cpp calls C's `isspace`), only space, tab,
    /// newline, vertical tab, form feed and carriage return.
    fn is_whitespace(&self, c: char) -> bool {
        if self.strip_ascii {
            c == ' ' || ('\t'..='\r').contains(&c)
        } else {
            c.is_whitespace()
        }
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<i32>, first: bool) {
        let normalized;
        let text = match &self.normalizer {
            Some(n) => {
                normalized = n.apply(text);
                normalized.as_str()
            }
            None => text,
        };
        for piece in self.pre_tokenizer.apply(text, first) {
            self.model(&piece, out);
        }
    }

    /// One pre-tokenized piece through the model (BPE merges, unigram Viterbi or WordPiece), memoized.
    fn model(&self, piece: &str, out: &mut Vec<i32>) {
        if let Some(c) = self.cache.read().unwrap().get(piece) {
            out.extend_from_slice(c);
            return;
        }
        let computed: Vec<i32> = match self.model_type {
            ModelType::Bpe => {
                if self.byte_level { self.bpe_uncached(piece) } else { self.bpe_chars_uncached(piece) }
            }
            ModelType::Unigram => self.unigram.as_ref().unwrap().encode(piece, &self.vocab, self.byte_fallback, &self.byte_token_ids),
            ModelType::Spm => self.spm.as_ref().unwrap().encode(piece),
            ModelType::WordPiece => self.word_piece(piece),
        };
        // Only short chunks are worth remembering (words, punctuation, short runs); long runs would let a single request
        // fill the cache with megabytes per entry.
        if piece.len() <= CACHE_MAX_PIECE_BYTES {
            let mut cache = self.cache.write().unwrap();
            if cache.len() < CACHE_LIMIT {
                cache.insert(piece.to_string(), Arc::from(computed.as_slice()));
            }
        }
        out.extend_from_slice(&computed);
    }

    fn bpe_uncached(&self, piece: &str) -> Vec<i32> {
        let bytes = piece.as_bytes();
        if self.ignore_merges {
            let whole = self.encode_byte_level(bytes);
            if let Some(&w) = self.vocab.get(&whole) {
                return vec![w];
            }
        }
        let mut sym: Vec<i32> = Vec::with_capacity(bytes.len());
        for &b in bytes {
            let id = self.byte_char_ids[b as usize];
            if id >= 0 {
                sym.push(id);
            }
        }
        self.merge_symbols(sym)
    }

    /// SentencePiece-style initial symbols: one per Unicode character; characters missing from the vocabulary become
    /// their `<0xXX>` byte tokens (byte_fallback) or the unknown token (fused when fuse_unk), or are dropped when
    /// neither exists.
    fn bpe_chars_uncached(&self, piece: &str) -> Vec<i32> {
        if self.ignore_merges {
            if let Some(&w) = self.vocab.get(piece) {
                return vec![w];
            }
        }
        let mut syms: Vec<i32> = Vec::with_capacity(piece.len() + 1);
        let mut last_unk = false;
        for (i, c) in piece.char_indices() {
            let cl = c.len_utf8();
            if let Some(&id) = self.vocab.get(&piece[i..i + cl]) {
                syms.push(id);
                last_unk = false;
                continue;
            }
            if self.byte_fallback {
                let bs = &piece.as_bytes()[i..i + cl];
                if bs.iter().all(|&b| self.byte_token_ids[b as usize] >= 0) {
                    syms.extend(bs.iter().map(|&b| self.byte_token_ids[b as usize]));
                    last_unk = false;
                    continue;
                }
            }
            if self.unk_id >= 0 && !(self.fuse_unk && last_unk) {
                syms.push(self.unk_id);
            }
            last_unk = self.unk_id >= 0;
        }
        self.merge_symbols(syms)
    }

    /// WordPiece, greedy longest-match-first: from the current position take the longest vocabulary entry that matches
    /// (written with the `continuing_subword_prefix` unless it starts the word), continue after it. A word with more
    /// than `max_input_chars_per_word` characters, or with a position where nothing matches, becomes a single unknown
    /// token as a whole.
    fn word_piece(&self, word: &str) -> Vec<i32> {
        let unk: Vec<i32> = if self.unk_id >= 0 { vec![self.unk_id] } else { Vec::new() };
        if word.chars().count() > self.wp_max_chars {
            return unk;
        }
        let n = word.len();
        let mut out = Vec::with_capacity(4);
        let mut start = 0;
        while start < n {
            let mut end = n;
            let mut found = -1;
            while start < end {
                let sub = &word[start..end];
                let id = if start > 0 {
                    let mut k = String::with_capacity(self.wp_prefix.len() + sub.len());
                    k.push_str(&self.wp_prefix);
                    k.push_str(sub);
                    self.vocab.get(&k).copied()
                } else {
                    self.vocab.get(sub).copied()
                };
                if let Some(id) = id {
                    found = id;
                    break;
                }
                end -= word[..end].chars().next_back().unwrap().len_utf8();
            }
            if found < 0 {
                return unk;
            }
            out.push(found);
            start = end;
        }
        out
    }

    /// Decoded bytes of a token under a [`Join`] decoder. WordPiece: a token other than the first loses its `##` prefix,
    /// or gets a space in front when it has none; with `cleanup` the reference's per-token clean-up of spaces before
    /// punctuation and English contractions follows. No decoder: the tokens are joined with spaces.
    fn joined_bytes(&self, token: &str, first: bool) -> Vec<u8> {
        let mut s = token.to_string();
        if self.join == Join::Space {
            if !first {
                s = format!(" {s}");
            }
        } else if self.join == Join::WordPiece {
            if !first {
                s = if !self.decode_prefix.is_empty() && s.starts_with(self.decode_prefix.as_str()) {
                    s[self.decode_prefix.len()..].to_string()
                } else {
                    format!(" {s}")
                };
            }
            if self.decode_cleanup {
                s = s
                    .replace(" .", ".")
                    .replace(" ?", "?")
                    .replace(" !", "!")
                    .replace(" ,", ",")
                    .replace(" ' ", "'")
                    .replace(" n't", "n't")
                    .replace(" 'm", "'m")
                    .replace(" do not", " don't")
                    .replace(" 's", "'s")
                    .replace(" 've", "'ve")
                    .replace(" 're", "'re");
            }
        }
        s.into_bytes()
    }

    /// Merges by rank with a min-heap of (rank, position) over a doubly linked list of symbols: the lowest-ranked pair,
    /// leftmost first, exactly the order a full rescan would pick. Entries go stale when either side of their pair has
    /// been merged away; they are verified on pop by re-reading the pair at that position (ranks are unique per pair,
    /// so an equal rank means the same pair).
    fn merge_symbols(&self, mut sym: Vec<i32>) -> Vec<i32> {
        let n = sym.len();
        if n < 2 {
            return sym;
        }
        let mut next: Vec<i32> = (0..n as i32).map(|i| if (i as usize) + 1 < n { i + 1 } else { -1 }).collect();
        let mut prev: Vec<i32> = (0..n as i32).map(|i| i - 1).collect();
        let mut heap: BinaryHeap<Reverse<u64>> = BinaryHeap::with_capacity(2 * n);
        for i in 0..n - 1 {
            self.offer(&mut heap, &sym, i, i + 1);
        }
        let mut alive = n;
        while let Some(Reverse(e)) = heap.pop() {
            let i = (e as u32) as usize;
            let j = next[i];
            if sym[i] < 0 || j < 0 {
                continue;
            }
            let j = j as usize;
            let v = self.merges.get(pair_key(sym[i], sym[j]));
            if v == MISSING || ((v as u64) >> 32) != (e >> 32) {
                continue;
            }
            sym[i] = v as i32; // the low 32 bits: the merged id
            sym[j] = -1;
            let k = next[j];
            next[i] = k;
            if k >= 0 {
                prev[k as usize] = i as i32;
                self.offer(&mut heap, &sym, i, k as usize);
            }
            if prev[i] >= 0 {
                self.offer(&mut heap, &sym, prev[i] as usize, i);
            }
            alive -= 1;
        }
        let mut out = Vec::with_capacity(alive);
        let mut i: i32 = 0;
        while i >= 0 {
            out.push(sym[i as usize]);
            i = next[i as usize];
        }
        out
    }

    fn offer(&self, heap: &mut BinaryHeap<Reverse<u64>>, sym: &[i32], left: usize, right: usize) {
        let v = self.merges.get(pair_key(sym[left], sym[right]));
        if v != MISSING {
            heap.push(Reverse(((v as u64) & 0xFFFF_FFFF_0000_0000) | left as u64));
        }
    }

    fn encode_byte_level(&self, bytes: &[u8]) -> String {
        bytes.iter().map(|&b| self.byte_to_char[b as usize]).collect()
    }

    fn decode_byte_level(&self, token: &str) -> Vec<u8> {
        let mut out = Vec::with_capacity(token.len());
        for c in token.chars() {
            let cu = c as u32 as usize;
            let b = if cu < self.char_to_byte.len() { self.char_to_byte[cu] } else { -1 };
            if b >= 0 {
                out.push(b as u8);
            } else {
                // not a byte-level symbol: keep its UTF-8 form
                let mut buf = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            }
        }
        out
    }

    /// SentencePiece decoding of one token: `<0xXX>` is one raw byte, U+2581 is a space.
    fn decode_sentence_piece(&self, token: &str) -> Vec<u8> {
        if self.byte_fallback && token.chars().count() == 6 && token.starts_with("<0x") && token.ends_with('>') {
            let cs: Vec<char> = token.chars().collect();
            if let (Some(hi), Some(lo)) = (jllm_base::javafmt::digit16(cs[3]), jllm_base::javafmt::digit16(cs[4])) {
                return vec![(hi << 4 | lo) as u8];
            }
        }
        token.replace('▁', " ").into_bytes()
    }

    /// `bosId` from a TemplateProcessing `single` template that starts with a special token, or -1.
    fn find_template_bos(&self, pp: Option<&Value>) -> i32 {
        let Some(pp) = pp else { return -1 };
        match pp.str("type", "") {
            "Sequence" => {
                if let Some(procs) = list(pp, "processors") {
                    for p in procs {
                        let r = self.find_template_bos(as_obj(p));
                        if r >= 0 {
                            return r;
                        }
                    }
                }
            }
            "TemplateProcessing" => {
                if let Some(single) = list(pp, "single") {
                    if let Some(first @ Value::Object(_)) = single.first() {
                        if let Some(name) = obj(first, "SpecialToken").and_then(|st| opt_str(st, "id")) {
                            let reg = obj(pp, "special_tokens").and_then(|st| obj(st, name));
                            if let Some(ids) = reg.and_then(|r| list(r, "ids")) {
                                if let Some(n) = ids.first().and_then(number_value) {
                                    return n as i32;
                                }
                            }
                            let id = self.token_id(name);
                            if id >= 0 {
                                return id;
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        -1
    }
}

fn number_value(v: &Value) -> Option<i64> {
    match v {
        Value::Long(n) => Some(*n),
        Value::Double(d) => Some(*d as i64),
        Value::Float(f) => Some(*f as i64),
        _ => None,
    }
}

/// How Java prints a `Number` or other value with `toString` in an error message.
fn display_java(v: &Value) -> String {
    match v {
        Value::Str(s) => s.clone(),
        other => json::write(other),
    }
}

#[inline]
fn pair_key(a: i32, b: i32) -> u64 {
    ((a as u32 as u64) << 32) | (b as u32 as u64)
}

/// A tokenizer_config special token is either a string or an object with a "content" field.
fn special_name(o: Option<&Value>) -> Option<String> {
    match o {
        Some(Value::Str(s)) => Some(s.clone()),
        Some(v @ Value::Object(_)) => opt_str(v, "content").map(str::to_string),
        _ => None,
    }
}

/// GPT-2 byte-to-unicode table: printable bytes map to themselves, the rest to U+0100 and up.
fn byte_mapping() -> ([char; 256], [i32; 512]) {
    let mut direct = [false; 256];
    for b in b'!'..=b'~' {
        direct[b as usize] = true;
    }
    for b in 0xA1..=0xACusize {
        direct[b] = true;
    }
    for b in 0xAE..=0xFFusize {
        direct[b] = true;
    }
    let mut to_char = ['\0'; 256];
    let mut to_byte = [-1i32; 512];
    let mut extra = 0u32;
    for b in 0..256usize {
        let c = if direct[b] {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
        to_char[b] = c;
        to_byte[c as usize] = b as i32;
    }
    (to_char, to_byte)
}

fn model_type(model: &Value) -> Result<ModelType> {
    let ty: String = match opt_str(model, "type") {
        Some(t) => t.to_string(),
        None => {
            // older files omit the tag; the reference then recognizes the model by its fields
            if matches!(model.get("vocab"), Some(Value::Array(_))) {
                "Unigram".into()
            } else if model.get("merges").is_none()
                && (model.get("continuing_subword_prefix").is_some() || model.get("max_input_chars_per_word").is_some())
            {
                "WordPiece".into()
            } else {
                "BPE".into()
            }
        }
    };
    match ty.as_str() {
        "BPE" => Ok(ModelType::Bpe),
        "Unigram" => Ok(ModelType::Unigram),
        "WordPiece" => Ok(ModelType::WordPiece),
        "LlamaSpm" => Ok(ModelType::Spm),
        _ => Err(Error::invalid(format!("unsupported model.type={ty} (supported: BPE, Unigram, WordPiece)"))),
    }
}

fn contains_type(node: Option<&Value>, ty: &str) -> bool {
    let Some(node) = node else { return false };
    if opt_str(node, "type") == Some(ty) {
        return true;
    }
    for key in ["normalizers", "pretokenizers", "decoders", "processors"] {
        if let Some(children) = list(node, key) {
            for c in children {
                if matches!(c, Value::Object(_)) && contains_type(Some(c), ty) {
                    return true;
                }
            }
        }
    }
    false
}

/// Rejects decoder constructs the decode path does not reproduce. Accepted: `ByteLevel`, `ByteFallback`, `Fuse`,
/// `Metaspace`, `Replace` of `▁` by a space, and `Strip` of leading spaces applied to the fused text (i.e. after a
/// `Fuse`). Returns whether the chain so far ends in fused text.
fn validate_decoder(node: Option<&Value>, mut fused: bool) -> Result<bool> {
    let Some(node) = node else { return Ok(fused) };
    let ty = node.str("type", "");
    match ty {
        "Sequence" => {
            if let Some(children) = list(node, "decoders") {
                for c in children {
                    fused = validate_decoder(as_obj(c), fused)?;
                }
            }
        }
        "ByteLevel" | "ByteFallback" | "Metaspace" => {}
        "Fuse" => fused = true,
        "Replace" => {
            let literal = obj(node, "pattern").and_then(|p| opt_str(p, "String"));
            if literal != Some("▁") || opt_str(node, "content") != Some(" ") {
                return Err(Error::invalid(format!(
                    "unsupported Replace decoder {} (only \"▁\" -> \" \" is implemented)",
                    json::write(node)
                )));
            }
        }
        "Strip" => {
            if !fused || node.str("content", " ") != " " || node.num("stop", 0) != 0 {
                return Err(Error::invalid(format!(
                    "unsupported Strip decoder {} (only leading spaces of the fused text are implemented)",
                    json::write(node)
                )));
            }
        }
        other => return Err(Error::invalid(format!("unsupported decoder type: {other}"))),
    }
    Ok(fused)
}

/// Rejects post-processors other than `TemplateProcessing` / `ByteLevel` (BERT / RoBERTa pairs).
fn validate_post_processor(node: Option<&Value>) -> Result<()> {
    let Some(node) = node else { return Ok(()) };
    match node.str("type", "") {
        "Sequence" => {
            if let Some(children) = list(node, "processors") {
                for c in children {
                    validate_post_processor(as_obj(c))?;
                }
            }
        }
        "ByteLevel" | "TemplateProcessing" => {}
        other => return Err(Error::invalid(format!("unsupported post_processor type: {other}"))),
    }
    Ok(())
}

/// How many leading spaces a `Strip` decoder (start>0) removes from the fused text.
fn decode_strip(node: Option<&Value>) -> usize {
    let Some(node) = node else { return 0 };
    let mut n: i64 = 0;
    if node.str("type", "") == "Strip" && node.str("content", " ") == " " {
        n = node.num("start", 0);
    }
    if let Some(children) = list(node, "decoders") {
        for c in children {
            n = n.max(decode_strip(as_obj(c)) as i64);
        }
    }
    n.max(0) as usize
}

/// True when a `Metaspace` decoder with a prefix scheme other than `never` is in the chain.
fn metaspace_prefix_decoder(node: Option<&Value>) -> bool {
    let Some(node) = node else { return false };
    if node.str("type", "") == "Metaspace" {
        return match opt_str(node, "prepend_scheme") {
            Some(s) => s != "never",
            None => node.bool("add_prefix_space", true),
        };
    }
    if let Some(children) = list(node, "decoders") {
        for c in children {
            if metaspace_prefix_decoder(as_obj(c)) {
                return true;
            }
        }
    }
    false
}

// ------------------------------------------------------------------ sequence encoder

/// Incremental encoder, see [`Tokenizer::new_sequence`].
pub struct SequenceEncoder<'a> {
    tok: &'a Tokenizer,
    out: Vec<i32>,
    run: String,
    /// Which added tokens the content path may match.
    content: Allowed,
    /// Anything (text or token) precedes the current run.
    consumed: bool,
    run_at_start: bool,
    pending_rstrip: bool,
    /// The last point where the ids so far are final and the encoding of the rest does not depend on what came before:
    /// right after an added token (one that does not swallow the whitespace after it), with no text pending. `(offset
    /// in the piece being appended where the rest starts, ids before it)`; see [`boundary_count`](Self::boundary_count).
    boundary: Option<(usize, usize)>,
    boundaries: usize,
}

impl<'a> SequenceEncoder<'a> {
    fn new(tok: &'a Tokenizer, content: Allowed) -> Self {
        SequenceEncoder {
            tok,
            out: Vec::with_capacity(64),
            run: String::new(),
            content,
            consumed: false,
            run_at_start: false,
            pending_rstrip: false,
            boundary: None,
            boundaries: 0,
        }
    }

    /// Number of boundaries reported so far; compare before and after an append to see whether it contained one.
    pub fn boundary_count(&self) -> usize {
        self.boundaries
    }

    /// The last boundary: `(offset in its piece, ids before it)`.
    pub fn last_boundary(&self) -> Option<(usize, usize)> {
        self.boundary
    }

    /// Appends a control string; added tokens in it become their ids.
    pub fn special(&mut self, text: &str) -> &mut Self {
        self.special_from(text, 0)
    }

    /// Appends untrusted text: special (and protected) tokens in it stay text, other added tokens are matched.
    pub fn text(&mut self, text: &str) -> &mut Self {
        self.text_from(text, 0)
    }

    /// [`special`](Self::special) of a piece from byte offset `from` (a boundary) on.
    pub fn special_from(&mut self, text: &str, from: usize) -> &mut Self {
        if text == IMAGE_MARK_TEXT {
            return self.image_mark();
        }
        self.scan(text, from, &Allowed::Any)
    }

    /// [`text`](Self::text) of a piece from byte offset `from` (a boundary) on.
    pub fn text_from(&mut self, text: &str, from: usize) -> &mut Self {
        let allowed = self.content.clone();
        self.scan(text, from, &allowed)
    }

    /// An image goes here: the pseudo id [`IMAGE_MARK`], which the vision layer replaces.
    fn image_mark(&mut self) -> &mut Self {
        self.flush_run();
        self.out.push(IMAGE_MARK);
        self.consumed = true;
        self.pending_rstrip = false;
        self
    }

    /// Leftmost-longest scan for the added tokens accepted by `allowed`; the rest is ordinary text.
    fn scan(&mut self, text: &str, from: usize, allowed: &Allowed) -> &mut Self {
        let tok = self.tok;
        let Some(trie) = tok.added_trie.as_ref() else {
            self.append_run(&text[from..]);
            return self;
        };
        let len = text.len();
        let mut last = from; // start of the plain text not yet appended
        let mut i = from;
        let pred = |id: i32| tok.allowed(allowed, id);
        while i < len {
            let c = text[i..].chars().next().unwrap();
            if !trie.may_start(c) {
                i += c.len_utf8();
                continue;
            }
            let Some((mlen, id)) = trie.longest(text, i, &pred) else {
                i += c.len_utf8();
                continue;
            };
            self.append_run(&text[last..i]);
            if tok.lstrip_ids.contains(&id) {
                let n = self.run.trim_end_matches(|ch| tok.is_whitespace(ch)).len();
                self.run.truncate(n);
            }
            self.flush_run();
            self.out.push(id);
            self.consumed = true;
            let mut end = i + mlen;
            let rs = tok.rstrip_ids.contains(&id);
            if rs {
                while end < len {
                    let ch = text[end..].chars().next().unwrap();
                    if !tok.is_whitespace(ch) {
                        break;
                    }
                    end += ch.len_utf8();
                }
            }
            self.pending_rstrip = rs && end == len;
            last = end;
            i = end;
            if !rs {
                self.boundary = Some((end, self.out.len()));
                self.boundaries += 1;
            }
        }
        if last < len {
            self.append_run(&text[last..]);
        }
        self
    }

    fn append_run(&mut self, t: &str) {
        let mut t = t;
        if self.pending_rstrip {
            t = t.trim_start_matches(|ch| self.tok.is_whitespace(ch));
        }
        if t.is_empty() {
            return;
        }
        self.pending_rstrip = false;
        if self.run.is_empty() {
            self.run_at_start = !self.consumed;
        }
        self.run.push_str(t);
    }

    fn flush_run(&mut self) {
        if !self.run.is_empty() {
            let run = std::mem::take(&mut self.run);
            self.tok.encode_ordinary(&run, &mut self.out, self.run_at_start);
            self.consumed = true;
        }
    }

    /// The ids so far, with any pending text encoded.
    pub fn to_vec(&mut self) -> Vec<i32> {
        self.flush_run();
        self.out.clone()
    }

    /// Consumes the encoder.
    pub fn into_ids(mut self) -> Vec<i32> {
        self.flush_run();
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A byte-level BPE with the full byte alphabet plus a few merges.
    fn tiny() -> Tokenizer {
        let (to_char, _) = byte_mapping();
        let mut vocab: Vec<String> = to_char.iter().map(|c| c.to_string()).collect();
        for t in ["ab", "abab", "Ġa"] {
            vocab.push(t.to_string());
        }
        let vocab_json: Vec<String> = vocab.iter().enumerate().map(|(i, t)| format!("{}:{i}", json::write(&Value::Str(t.clone())))).collect();
        let text = format!(
            r#"{{"model":{{"type":"BPE","vocab":{{{}}},"merges":["a b","ab ab","Ġ a"]}},
            "added_tokens":[{{"id":259,"content":"<s>","special":true}},{{"id":260,"content":"<t>","special":false}}],
            "pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"use_regex":true}},
            "decoder":{{"type":"ByteLevel"}}}}"#,
            vocab_json.join(",")
        );
        Tokenizer::from_json(&text, None).unwrap()
    }

    #[test]
    fn merges_by_rank_and_added_tokens() {
        let t = tiny();
        assert!(t.is_byte_level());
        let a = t.token_id("a");
        let b = t.token_id("b");
        assert_eq!(t.encode("abab"), vec![257]);
        assert_eq!(t.encode("ab ab"), vec![256, 32, 256]);
        assert_eq!(t.encode(" a"), vec![258]);
        assert_eq!(t.encode("b"), vec![b]);
        assert_eq!(t.encode("<s>ab"), vec![259, 256]);
        // content path: special tokens are text, other added tokens are matched
        assert_eq!(t.encode_with("<t>", false), vec![260]);
        assert_eq!(t.encode_with("<s>", false), t.encode_with("<", false).into_iter().chain(t.encode("s>")).collect::<Vec<_>>());
        assert_eq!(t.decode(&[257, 258, a]), "abab aa");
    }

    #[test]
    fn unsupported_constructs_fail_loudly() {
        let base = r#""model":{"type":"BPE","vocab":{"a":0},"merges":[]}"#;
        for (extra, msg) in [
            (r#","normalizer":{"type":"ByteLevel"}"#, "unsupported normalizer"),
            (r#","pre_tokenizer":{"type":"UnicodeScripts"}"#, "unsupported pre_tokenizer"),
            (r#","decoder":{"type":"CTC"}"#, "unsupported decoder"),
            (r#","post_processor":{"type":"RobertaProcessing"}"#, "unsupported post_processor"),
        ] {
            let e = Tokenizer::from_json(&format!("{{{base}{extra}}}"), None).err().unwrap();
            assert!(e.to_string().contains(msg), "{e}");
        }
    }
}
