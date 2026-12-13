//! Small accessors over `jllm_base::json::Value` with the semantics of `Json.map/list/str/...` on a possibly
//! absent node: anything that is not the expected type reads as absent.

use jllm_base::Value;

/// `Json.map(node, key)` as a node: the value when it is an object.
pub(crate) fn obj<'a>(node: &'a Value, key: &str) -> Option<&'a Value> {
    match node.get(key) {
        Some(v @ Value::Object(_)) => Some(v),
        _ => None,
    }
}

/// `Json.list(node, key)`.
pub(crate) fn list<'a>(node: &'a Value, key: &str) -> Option<&'a [Value]> {
    match node.get(key) {
        Some(Value::Array(a)) => Some(a),
        _ => None,
    }
}

/// `Json.str(node, key, null)`.
pub(crate) fn opt_str<'a>(node: &'a Value, key: &str) -> Option<&'a str> {
    match node.get(key) {
        Some(Value::Str(s)) => Some(s),
        _ => None,
    }
}

/// `node instanceof Map ? node : null` (what `Tokenizer.asMap` does).
pub(crate) fn as_obj(v: &Value) -> Option<&Value> {
    match v {
        Value::Object(_) => Some(v),
        _ => None,
    }
}

/// The `Number` under `key` as a double, if there is one.
pub(crate) fn number(node: &Value, key: &str) -> Option<f64> {
    match node.get(key) {
        Some(Value::Long(n)) => Some(*n as f64),
        Some(Value::Double(d)) => Some(*d),
        Some(Value::Float(f)) => Some(f64::from(*f)),
        _ => None,
    }
}
