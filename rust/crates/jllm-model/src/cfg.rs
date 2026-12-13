//! Reading `config.json` the way `json/Json.java`'s `map` / `list` / `str` / `num` / `dbl` / `bool` do on a possibly
//! missing object, plus Java's `toString` of a parsed value (error messages print config fragments with it).
#![forbid(unsafe_code)]

use jllm_base::{Error, Value, javafmt};

/// The member `key` of `o` when `o` is an object.
pub fn get<'a>(o: Option<&'a Value>, key: &str) -> Option<&'a Value> {
    o.and_then(|v| v.get(key))
}

/// `Json.map(o, key)` (null-safe on `o`): the nested object as a value.
pub fn map<'a>(o: Option<&'a Value>, key: &str) -> Option<&'a Value> {
    match get(o, key) {
        Some(v @ Value::Object(_)) => Some(v),
        _ => None,
    }
}

/// `Json.list(o, key)`.
pub fn list<'a>(o: Option<&'a Value>, key: &str) -> Option<&'a Vec<Value>> {
    match get(o, key) {
        Some(Value::Array(a)) => Some(a),
        _ => None,
    }
}

/// `Json.str(o, key, def)`.
pub fn str<'a>(o: Option<&'a Value>, key: &str, def: &'a str) -> &'a str {
    match get(o, key) {
        Some(Value::Str(s)) => s,
        _ => def,
    }
}

/// `Json.num(o, key, def)`: `Number.longValue()`.
pub fn num(o: Option<&Value>, key: &str, def: i64) -> i64 {
    get(o, key).and_then(Value::as_i64).unwrap_or(def)
}

/// `(int) Json.num(...)`: the long narrowed to an int (wraps like Java).
pub fn int(o: Option<&Value>, key: &str, def: i64) -> i32 {
    num(o, key, def) as i32
}

/// `Json.dbl(o, key, def)`.
pub fn dbl(o: Option<&Value>, key: &str, def: f64) -> f64 {
    get(o, key).and_then(Value::as_f64).unwrap_or(def)
}

/// `Json.bool(o, key, def)`.
pub fn bool(o: Option<&Value>, key: &str, def: bool) -> bool {
    match get(o, key) {
        Some(Value::Bool(b)) => *b,
        _ => def,
    }
}

/// `x instanceof Number n ? n.intValue() : ...`: `Long.intValue()` wraps, `Double.intValue()` saturates.
pub fn int_value(v: &Value) -> Option<i32> {
    match v {
        Value::Long(n) => Some(*n as i32),
        Value::Double(d) => Some(*d as i32),
        Value::Float(f) => Some(*f as i32),
        _ => None,
    }
}

/// `Number.floatValue()`.
pub fn float_value(v: &Value) -> Option<f32> {
    match v {
        Value::Long(n) => Some(*n as f32),
        Value::Double(d) => Some(*d as f32),
        Value::Float(f) => Some(*f),
        _ => None,
    }
}

/// `Json.dbl(c, key, def)` narrowed to a float, as `(float) Json.dbl(...)`.
pub fn float(o: Option<&Value>, key: &str, def: f64) -> f32 {
    dbl(o, key, def) as f32
}

/// `config.json: <key> must be a positive integer` check of `Families.requirePositive`.
pub fn require_positive(c: Option<&Value>, key: &str) -> jllm_base::Result<usize> {
    let v = num(c, key, 0);
    if v <= 0 || v > i64::from(i32::MAX) {
        return Err(Error::invalid(format!(
            "config.json: {key} must be a positive integer, got {}",
            match get(c, key) {
                Some(v) => java_to_string(v),
                None => "nothing".to_string(),
            }
        )));
    }
    Ok(v as usize)
}

/// `Families.intList`: absent or null gives the empty list, a number a one-entry list, a list of integral numbers
/// that list; anything else is an error with Java's message.
pub fn int_list(c: Option<&Value>, key: &str) -> jllm_base::Result<Vec<i32>> {
    let bad = |v: &Value| Error::invalid(format!("config.json: {key} must be an int or a list of ints, got {}", java_to_string(v)));
    match get(c, key) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(v @ (Value::Long(_) | Value::Double(_) | Value::Float(_))) => Ok(vec![int_value(v).unwrap()]),
        Some(v @ Value::Array(l)) => {
            let mut out = Vec::with_capacity(l.len());
            for o in l {
                // `n.doubleValue() != n.longValue()`: a fraction (or an out-of-range / NaN double) is rejected
                let ok = match o {
                    Value::Long(_) => true,
                    Value::Double(d) => *d == (*d as i64) as f64,
                    Value::Float(f) => f64::from(*f) == (*f as i64) as f64,
                    _ => false,
                };
                if !ok {
                    return Err(bad(v));
                }
                out.push(int_value(o).unwrap());
            }
            Ok(out)
        }
        Some(v) => Err(bad(v)),
    }
}

/// Java's `toString` of a parsed JSON value: `{k=v, k=v}`, `[a, b]`, `null`, numbers as `Long` / `Double`.
pub fn java_to_string(v: &Value) -> String {
    match v {
        Value::Null => "null".into(),
        Value::Bool(b) => b.to_string(),
        Value::Long(n) => n.to_string(),
        Value::Double(d) => javafmt::double_to_string(*d),
        Value::Float(f) => javafmt::float_to_string(*f),
        Value::Str(s) => s.clone(),
        Value::Array(a) => format!("[{}]", a.iter().map(java_to_string).collect::<Vec<_>>().join(", ")),
        Value::Object(m) => {
            format!("{{{}}}", m.iter().map(|(k, v)| format!("{k}={}", java_to_string(v))).collect::<Vec<_>>().join(", "))
        }
    }
}
