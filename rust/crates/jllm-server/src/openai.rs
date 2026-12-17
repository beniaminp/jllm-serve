//! Port of `server/OpenAiFeatures.java`: the OpenAI request fields beyond plain sampling, parsed and turned into
//! engine options, plus the response pieces they add (`n`, `best_of`, `logprobs` / `top_logprobs`, `logit_bias`,
//! `response_format`, `echo`, `suffix`). Shared by [`crate::api::ApiServer`] and later the web console's OpenAI
//! endpoints.
//!
//! Kept deliberately tight to the Java file: the same validation order, the same client-facing messages, the same
//! JSON key order and `Float` vs `Double` number types (Java's `Json.write` prints them differently).
#![forbid(unsafe_code)]

use jllm_base::javafmt::trim;
use jllm_base::{Error, Result, Value};
use jllm_engine::engine::{Completion, Decoding, Priority, Stats, TokenLogprob};
use jllm_engine::sampling::{JsonConstraint, MaskCache, Schema, TokenConstraint, TokenTable};
use jllm_tokenizer::javatext::decode_utf8;
use jllm_tokenizer::Tokenizer;
use std::sync::Arc;

/// Largest `n` / `best_of`: the choices run one after the other, so this bounds a request's time.
pub const MAX_N: i32 = 16;
/// Largest `top_logprobs` (chat) / `logprobs` (completions), as OpenAI's.
pub const MAX_TOP_LOGPROBS: i32 = 20;
/// Name of the request header that sets the priority when the body has no `priority` field.
pub const PRIORITY_HEADER: &str = "X-Jllm-Priority";

/// `OpenAiFeatures.Options`.
#[derive(Clone)]
pub struct Options {
    /// Choices returned.
    pub n: i32,
    /// Sequences generated (completions; `>= n`); the `n` with the highest cumulative log-probability are returned.
    pub best_of: i32,
    /// Whether the response carries logprobs.
    pub logprobs: bool,
    /// Alternatives per position.
    pub top_logprobs: i32,
    /// Completions: the prompt is returned in front of the completion.
    pub echo: bool,
    /// Completions: text after the insertion point (fill-in-the-middle), or `None`.
    pub suffix: Option<String>,
    /// Dense bias by token id, or `None`.
    pub logit_bias: Option<Vec<f32>>,
    /// The JSON constraint of `response_format`, or `None` for text.
    pub format: Option<Schema>,
    /// `"priority"`: interactive (the default) or background.
    pub priority: Priority,
}

impl Options {
    /// How many sequences the engine generates: `max(n, best_of)`.
    pub fn count(&self) -> usize {
        self.n.max(self.best_of) as usize
    }

    /// Whether the output is constrained to JSON.
    pub fn json(&self) -> bool {
        self.format.is_some()
    }

    /// The engine options for this request (logprobs are also computed when `best_of` needs them for ranking).
    pub fn decoding(&self, tok: &Tokenizer) -> Decoding {
        let mut d = Decoding {
            logit_bias: self.logit_bias.clone(),
            logprobs: self.logprobs || self.best_of > self.n,
            top_logprobs: self.top_logprobs.max(0) as usize,
            prompt_logprobs: self.echo && self.logprobs,
            constraint: None,
            priority: self.priority,
        };
        if let Some(f) = &self.format {
            let table: Arc<TokenTable> = TokenTable::for_tokenizer(tok);
            let masks = MaskCache::new(); // shared by the request's choices
            let schema = f.clone();
            d.constraint = Some(Arc::new(move || {
                Box::new(JsonConstraint::new(&schema, table.clone(), Some(masks.clone()))) as Box<dyn TokenConstraint>
            }));
        }
        d
    }
}

/// Gets `key` from a JSON object, with JSON `null` read as absent (Java's `Map.get` returning `null`).
fn get_nn<'a>(b: &'a indexmap::IndexMap<String, Value>, key: &str) -> Option<&'a Value> {
    b.get(key).filter(|v| !v.is_null())
}

fn jstr<'a>(b: &'a indexmap::IndexMap<String, Value>, key: &str, def: &'a str) -> &'a str {
    match b.get(key) {
        Some(Value::Str(s)) => s,
        _ => def,
    }
}

fn jbool(b: &indexmap::IndexMap<String, Value>, key: &str, def: bool) -> bool {
    match b.get(key) {
        Some(Value::Bool(x)) => *x,
        _ => def,
    }
}

fn jmap<'a>(b: &'a indexmap::IndexMap<String, Value>, key: &str) -> Option<&'a indexmap::IndexMap<String, Value>> {
    match b.get(key) {
        Some(Value::Object(m)) => Some(m),
        _ => None,
    }
}

/// Parses and validates the fields.
///
/// `vocab` is the number of token ids (for `logit_bias` keys). A bad or unsupported value is
/// `Error::InvalidArgument` with a client-facing message (Java `IllegalArgumentException`).
pub fn parse(b: &indexmap::IndexMap<String, Value>, chat: bool, vocab: i32) -> Result<Options> {
    let stream = jbool(b, "stream", false);
    let n = int_field(b, "n", 1, 1, MAX_N)?;
    let mut best_of = n;
    let logprobs;
    let mut top = 0;
    if chat {
        let lp = get_nn(b, "logprobs");
        if let Some(v) = lp
            && !matches!(v, Value::Bool(_)) {
                return Err(Error::invalid("'logprobs' must be a boolean on /v1/chat/completions"));
            }
        logprobs = matches!(lp, Some(Value::Bool(true)));
        if get_nn(b, "top_logprobs").is_some() {
            top = int_field(b, "top_logprobs", 0, 0, MAX_TOP_LOGPROBS)?;
            if !logprobs && top > 0 {
                return Err(Error::invalid("'top_logprobs' needs 'logprobs': true"));
            }
        }
        for f in ["echo", "suffix", "best_of"] {
            if let Some(v) = get_nn(b, f)
                && !matches!(v, Value::Bool(false)) {
                    return Err(Error::invalid(format!("'{f}' is only supported on /v1/completions")));
                }
        }
    } else {
        logprobs = get_nn(b, "logprobs").is_some_and(|v| !matches!(v, Value::Bool(false)));
        if logprobs {
            top = int_field(b, "logprobs", 0, 0, MAX_TOP_LOGPROBS)?;
        }
        best_of = int_field(b, "best_of", n, 1, MAX_N)?;
        if best_of < n {
            return Err(Error::invalid(format!("'best_of' ({best_of}) must be at least 'n' ({n})")));
        }
        if stream && best_of > 1 {
            return Err(Error::invalid("'best_of' cannot be used with 'stream'"));
        }
    }
    let echo = get_nn(b, "echo");
    if let Some(v) = echo
        && !matches!(v, Value::Bool(_)) {
            return Err(Error::invalid("'echo' must be a boolean"));
        }
    let suffix = get_nn(b, "suffix");
    if let Some(v) = suffix
        && !matches!(v, Value::Str(_)) {
            return Err(Error::invalid("'suffix' must be a string"));
        }
    if matches!(echo, Some(Value::Bool(true))) && suffix.is_some() {
        return Err(Error::invalid("'echo' and 'suffix' cannot be used together"));
    }
    Ok(Options {
        n,
        best_of,
        logprobs,
        top_logprobs: top,
        echo: matches!(echo, Some(Value::Bool(true))),
        suffix: match suffix {
            Some(Value::Str(s)) => Some(s.clone()),
            _ => None,
        },
        logit_bias: logit_bias(b, vocab)?,
        format: format(b)?,
        priority: priority(b)?,
    })
}

/// `"priority": "interactive" | "background"` (an extension of the OpenAI request): absent = interactive.
pub fn priority(b: &indexmap::IndexMap<String, Value>) -> Result<Priority> {
    let Some(p) = get_nn(b, "priority") else {
        return Ok(Priority::Interactive);
    };
    let Value::Str(name) = p else {
        return Err(Error::invalid("'priority' must be \"interactive\" or \"background\""));
    };
    Priority::parse(Some(name)).map_err(|e| Error::invalid(e.to_string()))
}

/// Puts the [`PRIORITY_HEADER`] header's value into `body` unless the body names a priority itself.
pub fn header_priority(body: &mut indexmap::IndexMap<String, Value>, header: Option<&str>) {
    if let Some(header) = header
        && !header.trim().is_empty() && get_nn(body, "priority").is_none() {
            body.insert("priority".to_string(), Value::Str(trim(header).to_string()));
        }
}

/// `logit_bias`: token id (as a string) to a bias in [-100, 100], as a dense array; `None` when absent.
pub fn logit_bias(b: &indexmap::IndexMap<String, Value>, vocab: i32) -> Result<Option<Vec<f32>>> {
    let Some(o) = get_nn(b, "logit_bias") else {
        return Ok(None);
    };
    let Value::Object(m) = o else {
        return Err(Error::invalid("'logit_bias' must be an object of token id -> bias"));
    };
    if m.is_empty() {
        return Ok(None);
    }
    let mut bias = vec![0f32; vocab.max(0) as usize];
    for (k, v) in m {
        let key = k.trim();
        let id: i32 = jllm_base::javafmt::parse_int(key).ok_or_else(|| {
            Error::invalid(format!("'logit_bias' keys must be token ids, got \"{k}\""))
        })?;
        if id < 0 || id >= vocab {
            return Err(Error::invalid(format!(
                "'logit_bias' token id {id} is outside the vocabulary [0, {vocab})"
            )));
        }
        let num = match v {
            Value::Long(n) => Some((*n as f64, *n as f32)),
            Value::Double(d) => Some((*d, *d as f32)),
            Value::Float(f) => Some((f64::from(*f), *f)),
            _ => None,
        };
        let Some((d, f)) = num else {
            return Err(Error::invalid(format!(
                "'logit_bias' values must be numbers in [-100, 100] (token {id})"
            )));
        };
        if !(-100.0..=100.0).contains(&d) {
            return Err(Error::invalid(format!(
                "'logit_bias' values must be numbers in [-100, 100] (token {id})"
            )));
        }
        bias[id as usize] = f;
    }
    Ok(Some(bias))
}

/// `response_format`: `None` for text, else the schema the output is constrained to.
pub fn format(b: &indexmap::IndexMap<String, Value>) -> Result<Option<Schema>> {
    let Some(o) = get_nn(b, "response_format") else {
        return Ok(None);
    };
    let Value::Object(fmt) = o else {
        return Err(Error::invalid(
            "'response_format' must be an object such as {\"type\": \"json_object\"}",
        ));
    };
    let ty = jstr(fmt, "type", "text");
    Ok(match ty {
        "text" => None,
        "json_object" => Some(Schema::any_object()),
        "json_schema" => {
            let js = jmap(fmt, "json_schema");
            let schema = js.and_then(|m| jmap(m, "schema"));
            let Some(schema) = schema else {
                return Err(Error::invalid(
                    "'response_format' of type json_schema needs {\"json_schema\": {\"schema\": {...}}}",
                ));
            };
            let compiled = Schema::compile(&Value::Object(schema.clone()))
                .map_err(|e| Error::invalid(format!("response_format: {e}")))?;
            Some(compiled)
        }
        other => {
            return Err(Error::invalid(format!(
                "'response_format' type must be text, json_object or json_schema (got \"{other}\")"
            )))
        }
    })
}

/// An integer field in `[min, max]`; fractions and other types are a 400.
fn int_field(
    b: &indexmap::IndexMap<String, Value>,
    key: &str,
    def: i32,
    min: i32,
    max: i32,
) -> Result<i32> {
    let Some(v) = get_nn(b, key) else {
        return Ok(def);
    };
    let x = match v {
        Value::Long(n) => *n as f64,
        Value::Double(d) => {
            if *d != d.round_ties_even() {
                return Err(Error::invalid(format!("'{key}' must be an integer")));
            }
            *d
        }
        Value::Float(f) => {
            let d = f64::from(*f);
            if d != d.round_ties_even() {
                return Err(Error::invalid(format!("'{key}' must be an integer")));
            }
            d
        }
        _ => return Err(Error::invalid(format!("'{key}' must be an integer"))),
    };
    if x < f64::from(min) || x > f64::from(max) {
        return Err(Error::invalid(format!(
            "'{key}' must be between {min} and {max}"
        )));
    }
    Ok(x as i32)
}

// ------------------------------------------------------------------ prompts

/// The fill-in-the-middle prompt for a completion between `prefix` and `suffix`, in the prefix-suffix-middle
/// order of the Qwen2.5-Coder family: `<|fim_prefix|>prefix<|fim_suffix|>suffix<|fim_middle|>`.
pub fn fim_prompt(tok: &Tokenizer, prefix: &str, suffix: &str) -> Result<Vec<i32>> {
    let pre = tok.token_id("<|fim_prefix|>");
    let suf = tok.token_id("<|fim_suffix|>");
    let mid = tok.token_id("<|fim_middle|>");
    if pre < 0 || suf < 0 || mid < 0 {
        return Err(Error::invalid(
            "'suffix' (fill-in-the-middle) needs a model whose tokenizer has the <|fim_prefix|>, <|fim_suffix|> and <|fim_middle|> tokens; this one has not",
        ));
    }
    let a = tok.encode(prefix);
    let c = tok.encode(suffix);
    let mut out = Vec::with_capacity(a.len() + c.len() + 3);
    out.push(pre);
    out.extend(a);
    out.push(suf);
    out.extend(c);
    out.push(mid);
    Ok(out)
}

// ------------------------------------------------------------------ results

/// The results to return: all of them, or for `best_of` the `n` most likely, most likely first.
pub fn select(all: Vec<Completion>, o: &Options) -> Vec<Completion> {
    if o.best_of <= o.n {
        return all;
    }
    let mut sorted = all;
    sorted.sort_by(|a, b| {
        b.cumulative_logprob()
            .partial_cmp(&a.cumulative_logprob())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    sorted.truncate(o.n.max(0) as usize);
    sorted
}

/// The usage of all generated sequences: the prompt once, the completion tokens of every sequence (also those
/// `best_of` discarded), the times added up.
pub fn total(all: &[Completion]) -> Stats {
    let f = all[0].stats.clone();
    let mut generated = 0usize;
    let mut drafted = 0usize;
    let mut accepted = 0usize;
    let mut forced = 0usize;
    let mut prefill = 0f64;
    let mut decode = 0f64;
    for r in all {
        let s = &r.stats;
        generated += s.generated_tokens;
        drafted += s.drafted_tokens;
        accepted += s.accepted_tokens;
        forced += s.forced_tokens;
        prefill += s.prefill_ms;
        decode += s.decode_ms;
    }
    Stats {
        prompt_tokens: f.prompt_tokens,
        cached_tokens: f.cached_tokens,
        generated_tokens: generated,
        prefill_ms: prefill,
        decode_ms: decode,
        drafted_tokens: drafted,
        accepted_tokens: accepted,
        forced_tokens: forced,
    }
}

/// A token's text: its bytes as UTF-8 (a fragment of a multi-byte character shows as U+FFFD).
pub fn token_text(tok: &Tokenizer, id: i32) -> String {
    decode_utf8(tok.token_bytes(id))
}

fn bytes(tok: &Tokenizer, id: i32) -> Value {
    Value::Array(
        tok.token_bytes(id)
            .iter()
            .map(|&x| Value::Long(i64::from(x)))
            .collect(),
    )
}

/// Chat `choices[].logprobs`: `{"content": [{token, logprob, bytes, top_logprobs}, ...]}` plus `"refusal": null`.
pub fn chat_logprobs(lps: &[TokenLogprob], tok: &Tokenizer) -> Value {
    let content: Vec<Value> = lps
        .iter()
        .map(|lp| {
            let top: Vec<Value> = lp
                .top_tokens
                .iter()
                .zip(lp.top_logprobs.iter())
                .map(|(&id, &p)| {
                    Value::obj([
                        ("token", Value::Str(token_text(tok, id))),
                        ("logprob", Value::Float(p)),
                        ("bytes", bytes(tok, id)),
                    ])
                })
                .collect();
            Value::obj([
                ("token", Value::Str(token_text(tok, lp.token))),
                ("logprob", Value::Float(lp.logprob)),
                ("bytes", bytes(tok, lp.token)),
                ("top_logprobs", Value::Array(top)),
            ])
        })
        .collect();
    Value::obj([("content", Value::Array(content)), ("refusal", Value::Null)])
}

/// Completions `choices[].logprobs`: parallel lists `tokens`, `token_logprobs`, `top_logprobs` (a token-to-logprob
/// object per position that, like OpenAI's, also holds the chosen token) and `text_offset`.
///
/// `offset` is the text offset of the first token; advanced past the last one (Java's `int[] offset` of length 1).
pub fn completion_logprobs(
    ids: &[i32],
    lps: &[Option<TokenLogprob>],
    tok: &Tokenizer,
    offset: &mut i32,
) -> Value {
    let mut tokens = Vec::with_capacity(ids.len());
    let mut logprobs = Vec::with_capacity(ids.len());
    let mut tops = Vec::with_capacity(ids.len());
    let mut offsets = Vec::with_capacity(ids.len());
    for (i, &id) in ids.iter().enumerate() {
        let text = token_text(tok, id);
        let lp = lps.get(i).and_then(|x| x.as_ref());
        logprobs.push(match lp {
            Some(l) => Value::Float(l.logprob),
            None => Value::Null,
        });
        if let Some(l) = lp {
            let mut t: Vec<(String, Value)> = Vec::new();
            for (&tid, &p) in l.top_tokens.iter().zip(l.top_logprobs.iter()) {
                let key = token_text(tok, tid);
                if !t.iter().any(|(k, _)| k == &key) {
                    t.push((key, Value::Float(p)));
                }
            }
            if !t.iter().any(|(k, _)| k == &text) {
                t.push((text.clone(), Value::Float(l.logprob)));
            }
            // keep insertion order in Value::Object
            let mut m = indexmap::IndexMap::new();
            for (k, v) in t {
                m.insert(k, v);
            }
            tops.push(Value::Object(m));
        } else {
            tops.push(Value::Null);
        }
        tokens.push(Value::Str(text.clone()));
        offsets.push(Value::Long(i64::from(*offset)));
        // Java String.length(): UTF-16 code units
        *offset += text.encode_utf16().count() as i32;
    }
    Value::obj([
        ("tokens", Value::Array(tokens)),
        ("token_logprobs", Value::Array(logprobs)),
        ("top_logprobs", Value::Array(tops)),
        ("text_offset", Value::Array(offsets)),
    ])
}

/// The `logprobs` of an echoed prompt (completions with `echo`): the prompt tokens from `from` on, the first without
/// a log-probability when nothing precedes it.
pub fn echo_logprobs(
    prompt: &[i32],
    from: usize,
    prompt_lps: Option<&[Option<TokenLogprob>]>,
    tok: &Tokenizer,
    offset: &mut i32,
) -> Value {
    let ids = &prompt[from.min(prompt.len())..];
    let mut lps: Vec<Option<TokenLogprob>> = Vec::with_capacity(ids.len());
    for i in from.min(prompt.len())..prompt.len() {
        lps.push(prompt_lps.and_then(|v| v.get(i).cloned()).flatten());
    }
    completion_logprobs(ids, &lps, tok, offset)
}

/// The `logprobs` of a whole choice in a non-streamed response.
pub fn choice_logprobs(
    chat: bool,
    r: &Completion,
    o: &Options,
    prompt: &[i32],
    echo_from: usize,
    tok: &Tokenizer,
) -> Value {
    let generated: &[TokenLogprob] = r.logprobs.as_deref().unwrap_or(&[]);
    if chat {
        return chat_logprobs(generated, tok);
    }
    let mut lps: Vec<Option<TokenLogprob>> = Vec::new();
    let mut ids: Vec<i32> = generated.iter().map(|l| l.token).collect();
    if o.echo {
        let from = echo_from.min(prompt.len());
        for i in from..prompt.len() {
            lps.push(r.prompt_logprobs.as_ref().and_then(|v| v.get(i).cloned()).flatten());
        }
        let mut both: Vec<i32> = prompt[from..].to_vec();
        both.extend_from_slice(&ids);
        ids = both;
    }
    lps.extend(generated.iter().cloned().map(Some));
    let mut offset = 0;
    completion_logprobs(&ids, &lps, tok, &mut offset)
}

/// The `logprobs` of a streamed chunk: the tokens generated since the last chunk (`pending`, which is cleared), or
/// `None` when there are none.
pub fn drain_logprobs(
    chat: bool,
    pending: &mut Vec<TokenLogprob>,
    tok: &Tokenizer,
    offset: &mut i32,
) -> Option<Value> {
    if pending.is_empty() {
        return None;
    }
    let lps = std::mem::take(pending);
    Some(if chat {
        chat_logprobs(&lps, tok)
    } else {
        let ids: Vec<i32> = lps.iter().map(|l| l.token).collect();
        let wrapped: Vec<Option<TokenLogprob>> = lps.into_iter().map(Some).collect();
        completion_logprobs(&ids, &wrapped, tok, offset)
    })
}

/// The token ids of a list of logprobs.
pub fn ids(lps: &[TokenLogprob]) -> Vec<i32> {
    lps.iter().map(|l| l.token).collect()
}

