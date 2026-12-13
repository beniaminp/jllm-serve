//! Small helpers the GGUF metadata mapping shares: Java's `instanceof Number` / `long[]` / `boolean[]` tests on a
//! [`MetaValue`], the `IOException` error value, and the config map the mapping builds.
#![forbid(unsafe_code)]

use indexmap::IndexMap;
use jllm_base::{Error, Value, javafmt};
use jllm_formats::{GgufFile, MetaValue};

/// The Hugging Face `config.json` a GGUF's metadata describes, in insertion order (a Java `LinkedHashMap`).
pub type Config = IndexMap<String, Value>;

/// `new IOException(msg)`.
pub fn io(msg: impl Into<String>) -> Error {
    Error::Io(std::io::Error::other(msg.into()))
}

/// `g.get(key) instanceof Number n ? n : null`.
pub fn number<'a>(g: &'a GgufFile, key: &str) -> Option<&'a MetaValue> {
    g.get(key).filter(|v| matches!(v, MetaValue::Int(_) | MetaValue::Float(_)))
}

/// `g.get(key) instanceof Number n ? n.longValue()`.
pub fn long(g: &GgufFile, key: &str) -> Option<i64> {
    number(g, key).and_then(MetaValue::as_long)
}

/// `g.get(key) instanceof Number n ? n.doubleValue()`.
pub fn double(g: &GgufFile, key: &str) -> Option<f64> {
    number(g, key).and_then(MetaValue::as_double)
}

/// `g.get(key) instanceof boolean[]`.
pub fn bools<'a>(g: &'a GgufFile, key: &str) -> Option<&'a [bool]> {
    match g.get(key) {
        Some(MetaValue::Bools(b)) => Some(b),
        _ => None,
    }
}

/// `n.toString()` of a metadata number (error messages).
pub fn show(v: &MetaValue) -> String {
    match v {
        MetaValue::Int(i) => i.to_string(),
        MetaValue::Float(f) => javafmt::double_to_string(*f),
        other => other.to_string(),
    }
}

/// A metadata key that must be a positive number (`GgufArchitecture.need`).
pub fn need(g: &GgufFile, key: &str) -> Result<i64, Error> {
    let Some(v) = number(g, key) else { return Err(io(format!("GGUF metadata has no {key}"))) };
    let n = v.as_long().unwrap_or(0);
    if n <= 0 {
        return Err(io(format!("GGUF metadata {key} must be positive, got {}", show(v))));
    }
    Ok(n)
}

/// An attention head count must be one number for the whole model (some architectures store one per layer).
pub fn scalar(g: &GgufFile, key: &str) -> Result<i64, Error> {
    if matches!(g.get(key), Some(MetaValue::Ints(_))) {
        return Err(io(format!("GGUF metadata {key} is a per-layer array, which is not supported")));
    }
    need(g, key)
}

pub fn put(c: &mut Config, key: &str, v: impl Into<Value>) {
    c.insert(key.to_string(), v.into());
}

/// `c.get(key)` as a Java `Number`'s `longValue()` (0 when absent: the callers only read keys they put).
pub fn get_long(c: &Config, key: &str) -> i64 {
    c.get(key).and_then(Value::as_i64).unwrap_or(0)
}

/// The token ids of `tokenizer.ggml.eos_token_id` and `eot_token_id`, without repeats, as a JSON list.
pub fn eos_list(g: &GgufFile) -> Value {
    let mut eos: Vec<i64> = Vec::new();
    for k in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"] {
        if let Some(e) = long(g, k)
            && !eos.contains(&e)
        {
            eos.push(e);
        }
    }
    Value::array(eos)
}
