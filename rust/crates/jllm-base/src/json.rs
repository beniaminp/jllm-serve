//! Port of `json/Json.java`: a minimal JSON parser and writer.
//!
//! Objects keep insertion order (`LinkedHashMap` in Java, [`IndexMap`] here), integral numbers are
//! [`Value::Long`] (falling back to [`Value::Double`] when they do not fit), everything else numeric is
//! [`Value::Double`]. The writer reproduces the Java output byte for byte, including `Double.toString` /
//! `Float.toString` number formatting and `NaN`/`Infinity` written as `null`.
//!
//! Differences that cannot be avoided: a Rust `String` is UTF-8 and cannot hold a lone UTF-16 surrogate, so
//! `"\ud800"` parses to U+FFFD (a valid pair `"\ud83d\ude00"` becomes the one character, as in Java).
//! Error offsets are counted in UTF-16 units like Java's. The message of an error about a supplementary
//! character (`unexpected character '<one lone surrogate>'` in Java) shows the whole character.

use crate::error::{Error, Result};
use crate::javafmt;
use indexmap::IndexMap;
use std::fmt;

/// Maximum number of nested arrays/objects; deeper input is rejected rather than overflowing the stack.
pub const MAX_DEPTH: usize = 256;

/// A JSON value. `Float` exists only for writing (Java code puts `Float` objects and `float[]` into maps and
/// they print with `Float.toString`); the parser never produces it.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum Value {
    #[default]
    Null,
    Bool(bool),
    Long(i64),
    Double(f64),
    Float(f32),
    Str(String),
    Array(Vec<Value>),
    Object(IndexMap<String, Value>),
}

/// Parses `text` (`Json.parse`): one value, surrounded by optional white space.
pub fn parse(text: &str) -> Result<Value> {
    let mut p = Parser {
        s: text,
        pos: 0,
        depth: 0,
        skew_at: usize::MAX,
    };
    p.skip_ws();
    let v = p.value()?;
    p.skip_ws();
    if p.pos != text.len() {
        return Err(p.error("trailing characters"));
    }
    Ok(v)
}

/// `Json.parseObject`: like [`parse`] but the top level must be an object.
pub fn parse_object(text: &str) -> Result<IndexMap<String, Value>> {
    match parse(text)? {
        Value::Object(m) => Ok(m),
        _ => Err(Error::invalid("expected a JSON object")),
    }
}

/// `Json.write`: the compact JSON text of `v`.
pub fn write(v: &Value) -> String {
    let mut s = String::new();
    write_to(v, &mut s);
    s
}

/// `Json.write(Object, StringBuilder)`.
pub fn write_to(v: &Value, sb: &mut String) {
    match v {
        Value::Null => sb.push_str("null"),
        Value::Bool(b) => sb.push_str(if *b { "true" } else { "false" }),
        Value::Long(n) => sb.push_str(&n.to_string()),
        Value::Double(d) if !d.is_finite() => sb.push_str("null"),
        Value::Double(d) => sb.push_str(&javafmt::double_to_string(*d)),
        Value::Float(f) if !f.is_finite() => sb.push_str("null"),
        Value::Float(f) => sb.push_str(&javafmt::float_to_string(*f)),
        Value::Str(s) => write_string(s, sb),
        Value::Object(m) => {
            sb.push('{');
            for (i, (k, v)) in m.iter().enumerate() {
                if i > 0 {
                    sb.push(',');
                }
                write_string(k, sb);
                sb.push(':');
                write_to(v, sb);
            }
            sb.push('}');
        }
        Value::Array(a) => {
            sb.push('[');
            for (i, v) in a.iter().enumerate() {
                if i > 0 {
                    sb.push(',');
                }
                write_to(v, sb);
            }
            sb.push(']');
        }
    }
}

/// The string escaping of `Json.writeString`: the short escapes, `\u00xx` (lower case hex) for other controls
/// and for U+2028 / U+2029; everything else, including non-ASCII, is written as is.
pub fn write_string(s: &str, sb: &mut String) {
    sb.push('"');
    for c in s.chars() {
        match c {
            '"' => sb.push_str("\\\""),
            '\\' => sb.push_str("\\\\"),
            '\n' => sb.push_str("\\n"),
            '\r' => sb.push_str("\\r"),
            '\t' => sb.push_str("\\t"),
            '\u{8}' => sb.push_str("\\b"),
            '\u{c}' => sb.push_str("\\f"),
            c if (c as u32) < 0x20 || c == '\u{2028}' || c == '\u{2029}' => {
                sb.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => sb.push(c),
        }
    }
    sb.push('"');
}

impl fmt::Display for Value {
    /// The compact JSON text, as [`write`].
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&write(self))
    }
}

// ------------------------------------------------------------------ parser

struct Parser<'a> {
    s: &'a str,
    /// Byte offset; always on a char boundary.
    pos: usize,
    depth: usize,
    /// Byte offset just after a supplementary character that `next()` consumed: Java consumed only its first
    /// UTF-16 unit, so an error reported at exactly that position counts one unit less.
    skew_at: usize,
}

impl Parser<'_> {
    fn error(&self, msg: impl fmt::Display) -> Error {
        let mut offset: usize = self.s[..self.pos].encode_utf16().count();
        if self.pos == self.skew_at {
            offset -= 1;
        }
        Error::Json(format!("JSON {msg} at offset {offset}"))
    }

    fn enter(&mut self) -> Result<()> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(self.error(format!("nesting deeper than {MAX_DEPTH}")));
        }
        Ok(())
    }

    fn byte(&self) -> Option<u8> {
        self.s.as_bytes().get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while matches!(self.byte(), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.pos += 1;
        }
    }

    fn value(&mut self) -> Result<Value> {
        let Some(c) = self.s[self.pos..].chars().next() else {
            return Err(self.error("unexpected end"));
        };
        match c {
            '{' => self.object(),
            '[' => self.array(),
            '"' => Ok(Value::Str(self.string()?)),
            't' => self.literal("true", Value::Bool(true)),
            'f' => self.literal("false", Value::Bool(false)),
            'n' => self.literal("null", Value::Null),
            '-' | '0'..='9' => self.number(),
            _ => Err(self.error(format!("unexpected character '{c}'"))),
        }
    }

    fn literal(&mut self, word: &str, v: Value) -> Result<Value> {
        if !self.s[self.pos..].starts_with(word) {
            return Err(self.error("invalid literal"));
        }
        self.pos += word.len();
        Ok(v)
    }

    fn object(&mut self) -> Result<Value> {
        self.enter()?;
        let mut m = IndexMap::new();
        self.pos += 1; // {
        self.skip_ws();
        if self.peek()? == '}' {
            self.pos += 1;
            self.depth -= 1;
            return Ok(Value::Object(m));
        }
        loop {
            self.skip_ws();
            if self.peek()? != '"' {
                return Err(self.error("expected object key"));
            }
            let key = self.string()?;
            self.skip_ws();
            self.expect(':')?;
            self.skip_ws();
            // LinkedHashMap.put on a repeated key keeps the first position and replaces the value: so does IndexMap
            m.insert(key, self.value()?);
            self.skip_ws();
            match self.next()? {
                '}' => {
                    self.depth -= 1;
                    return Ok(Value::Object(m));
                }
                ',' => {}
                _ => return Err(self.error("expected ',' or '}'")),
            }
        }
    }

    fn array(&mut self) -> Result<Value> {
        self.enter()?;
        let mut list = Vec::new();
        self.pos += 1; // [
        self.skip_ws();
        if self.peek()? == ']' {
            self.pos += 1;
            self.depth -= 1;
            return Ok(Value::Array(list));
        }
        loop {
            self.skip_ws();
            list.push(self.value()?);
            self.skip_ws();
            match self.next()? {
                ']' => {
                    self.depth -= 1;
                    return Ok(Value::Array(list));
                }
                ',' => {}
                _ => return Err(self.error("expected ',' or ']'")),
            }
        }
    }

    fn string(&mut self) -> Result<String> {
        self.pos += 1; // opening quote
        let start = self.pos;
        let bytes = self.s.as_bytes();
        // fast path: no escapes. '"' and '\\' are ASCII, so a byte scan never splits a character.
        while self.pos < bytes.len() {
            match bytes[self.pos] {
                b'"' => {
                    let r = self.s[start..self.pos].to_string();
                    self.pos += 1;
                    return Ok(r);
                }
                b'\\' => break,
                _ => self.pos += 1,
            }
        }
        let mut sb: Vec<u16> = self.s[start..self.pos].encode_utf16().collect();
        while self.pos < bytes.len() {
            let c = self.s[self.pos..].chars().next().expect("in range");
            self.pos += c.len_utf8();
            if c == '"' {
                return Ok(String::from_utf16_lossy(&sb));
            }
            if c != '\\' {
                let mut buf = [0u16; 2];
                sb.extend_from_slice(c.encode_utf16(&mut buf));
                continue;
            }
            let e = self.next()?;
            match e {
                '"' => sb.push('"' as u16),
                '\\' => sb.push('\\' as u16),
                '/' => sb.push('/' as u16),
                'b' => sb.push(8),
                'f' => sb.push(12),
                'n' => sb.push(10),
                'r' => sb.push(13),
                't' => sb.push(9),
                'u' => {
                    let unit = self
                        .hex4()
                        .ok_or_else(|| self.error("bad unicode escape"))?;
                    sb.push(unit);
                }
                _ => return Err(self.error(format!("bad escape '\\{e}'"))),
            }
        }
        Err(self.error("unterminated string"))
    }

    /// Four hex digits at `pos` (as `Character.digit(c, 16)` reads them); advances only on success.
    fn hex4(&mut self) -> Option<u16> {
        let mut cp = 0u32;
        let mut len = 0;
        let mut chars = self.s[self.pos..].chars();
        for _ in 0..4 {
            let c = chars.next()?; // fewer than 4 units left
            cp = (cp << 4) | javafmt::digit16(c)?; // rejects signs and anything else parseInt would tolerate
            len += c.len_utf8();
        }
        self.pos += len;
        Some(cp as u16)
    }

    /// RFC 8259 number grammar: `-? (0 | [1-9][0-9]*) (. [0-9]+)? ([eE] [+-]? [0-9]+)?`.
    fn number(&mut self) -> Result<Value> {
        let start = self.pos;
        if self.byte() == Some(b'-') {
            self.pos += 1;
        }
        if self.byte() == Some(b'0') {
            self.pos += 1;
            if matches!(self.byte(), Some(b'0'..=b'9')) {
                return Err(self.error("invalid number: leading zero"));
            }
        } else if self.digits() == 0 {
            return Err(self.error("invalid number"));
        }
        let mut integral = true;
        if self.byte() == Some(b'.') {
            integral = false;
            self.pos += 1;
            if self.digits() == 0 {
                return Err(self.error("invalid number: expected digits after '.'"));
            }
        }
        if matches!(self.byte(), Some(b'e' | b'E')) {
            integral = false;
            self.pos += 1;
            if matches!(self.byte(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if self.digits() == 0 {
                return Err(self.error("invalid number: expected exponent digits"));
            }
        }
        let num = &self.s[start..self.pos];
        // too large for a long: keep it as a double
        if integral && let Ok(n) = num.parse::<i64>() {
            return Ok(Value::Long(n));
        }
        Ok(Value::Double(
            num.parse::<f64>().expect("validated number grammar"),
        ))
    }

    fn digits(&mut self) -> usize {
        let st = self.pos;
        while matches!(self.byte(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        self.pos - st
    }

    fn peek(&self) -> Result<char> {
        match self.s[self.pos..].chars().next() {
            Some(c) => Ok(c),
            None => Err(self.error("unexpected end")),
        }
    }

    fn next(&mut self) -> Result<char> {
        let c = self.peek()?;
        self.pos += c.len_utf8();
        if c.len_utf16() == 2 {
            self.skew_at = self.pos;
        }
        Ok(c)
    }

    fn expect(&mut self, c: char) -> Result<()> {
        if self.next()? != c {
            return Err(self.error(format!("expected '{c}'")));
        }
        Ok(())
    }
}

// ------------------------------------------------------------------ construction and accessors

impl Value {
    /// `Json.obj(k1, v1, k2, v2, ...)`: an insertion-ordered object.
    pub fn obj<K, V, I>(pairs: I) -> Value
    where
        K: Into<String>,
        V: Into<Value>,
        I: IntoIterator<Item = (K, V)>,
    {
        Value::Object(
            pairs
                .into_iter()
                .map(|(k, v)| (k.into(), v.into()))
                .collect(),
        )
    }

    /// An array from anything convertible (`int[]`, `long[]`, `float[]`, `double[]` in Java).
    pub fn array<V: Into<Value>, I: IntoIterator<Item = V>>(items: I) -> Value {
        Value::Array(items.into_iter().map(Into::into).collect())
    }

    /// The value of `key` when `self` is an object (`o instanceof Map m ? m.get(key) : null`).
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Object(m) => m.get(key),
            _ => None,
        }
    }

    /// `Json.map(o, key)`: the nested object, or `None`.
    pub fn map(&self, key: &str) -> Option<&IndexMap<String, Value>> {
        match self.get(key) {
            Some(Value::Object(m)) => Some(m),
            _ => None,
        }
    }

    /// `Json.list(o, key)`: the nested array, or `None`.
    pub fn list(&self, key: &str) -> Option<&Vec<Value>> {
        match self.get(key) {
            Some(Value::Array(a)) => Some(a),
            _ => None,
        }
    }

    /// `Json.str(o, key, def)`.
    pub fn str<'a>(&'a self, key: &str, def: &'a str) -> &'a str {
        match self.get(key) {
            Some(Value::Str(s)) => s,
            _ => def,
        }
    }

    /// `Json.num(o, key, def)`: `Number.longValue()` (a double saturates, NaN gives 0).
    pub fn num(&self, key: &str, def: i64) -> i64 {
        match self.get(key) {
            Some(Value::Long(n)) => *n,
            Some(Value::Double(d)) => *d as i64,
            Some(Value::Float(f)) => *f as i64,
            _ => def,
        }
    }

    /// `Json.dbl(o, key, def)`: `Number.doubleValue()`.
    pub fn dbl(&self, key: &str, def: f64) -> f64 {
        match self.get(key) {
            Some(Value::Long(n)) => *n as f64,
            Some(Value::Double(d)) => *d,
            Some(Value::Float(f)) => f64::from(*f),
            _ => def,
        }
    }

    /// `Json.bool(o, key, def)`.
    pub fn bool(&self, key: &str, def: bool) -> bool {
        match self.get(key) {
            Some(Value::Bool(b)) => *b,
            _ => def,
        }
    }

    /// The string, when this is one.
    pub fn as_str(&self) -> Option<&str> {
        if let Value::Str(s) = self {
            Some(s)
        } else {
            None
        }
    }

    /// The elements, when this is an array.
    pub fn as_array(&self) -> Option<&Vec<Value>> {
        if let Value::Array(a) = self {
            Some(a)
        } else {
            None
        }
    }

    /// The members, when this is an object.
    pub fn as_object(&self) -> Option<&IndexMap<String, Value>> {
        if let Value::Object(m) = self {
            Some(m)
        } else {
            None
        }
    }

    /// `Number.longValue()` of a number value.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Long(n) => Some(*n),
            Value::Double(d) => Some(*d as i64),
            Value::Float(f) => Some(*f as i64),
            _ => None,
        }
    }

    /// `Number.doubleValue()` of a number value.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Long(n) => Some(*n as f64),
            Value::Double(d) => Some(*d),
            Value::Float(f) => Some(f64::from(*f)),
            _ => None,
        }
    }

    /// The boolean, when this is one.
    pub fn as_bool(&self) -> Option<bool> {
        if let Value::Bool(b) = self {
            Some(*b)
        } else {
            None
        }
    }

    /// True for `null`.
    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }
}

impl From<bool> for Value {
    fn from(v: bool) -> Self {
        Value::Bool(v)
    }
}
impl From<i32> for Value {
    fn from(v: i32) -> Self {
        Value::Long(i64::from(v))
    }
}
impl From<u32> for Value {
    fn from(v: u32) -> Self {
        Value::Long(i64::from(v))
    }
}
impl From<i64> for Value {
    fn from(v: i64) -> Self {
        Value::Long(v)
    }
}
impl From<usize> for Value {
    fn from(v: usize) -> Self {
        Value::Long(v as i64)
    }
}
impl From<f64> for Value {
    fn from(v: f64) -> Self {
        Value::Double(v)
    }
}
impl From<f32> for Value {
    fn from(v: f32) -> Self {
        Value::Float(v)
    }
}
impl From<&str> for Value {
    fn from(v: &str) -> Self {
        Value::Str(v.to_string())
    }
}
impl From<String> for Value {
    fn from(v: String) -> Self {
        Value::Str(v)
    }
}
impl From<Vec<Value>> for Value {
    fn from(v: Vec<Value>) -> Self {
        Value::Array(v)
    }
}
impl From<IndexMap<String, Value>> for Value {
    fn from(v: IndexMap<String, Value>) -> Self {
        Value::Object(v)
    }
}
impl<T: Into<Value>> From<Option<T>> for Value {
    fn from(v: Option<T>) -> Self {
        v.map_or(Value::Null, Into::into)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn err(text: &str) -> String {
        parse(text).unwrap_err().to_string()
    }

    #[test]
    fn scalars() {
        assert_eq!(parse("null").unwrap(), Value::Null);
        assert_eq!(parse(" true ").unwrap(), Value::Bool(true));
        assert_eq!(parse("-0").unwrap(), Value::Long(0));
        assert_eq!(parse("12").unwrap(), Value::Long(12));
        assert_eq!(parse("1e5").unwrap(), Value::Double(100000.0));
        assert_eq!(parse("9223372036854775807").unwrap(), Value::Long(i64::MAX));
        assert_eq!(
            parse("-9223372036854775808").unwrap(),
            Value::Long(i64::MIN)
        );
        assert_eq!(
            parse("9223372036854775808").unwrap(),
            Value::Double(9223372036854775808.0)
        );
        assert_eq!(parse("1e999").unwrap(), Value::Double(f64::INFINITY));
    }

    #[test]
    fn errors_match_java() {
        assert_eq!(err("01"), "JSON invalid number: leading zero at offset 1");
        assert_eq!(
            err("1."),
            "JSON invalid number: expected digits after '.' at offset 2"
        );
        assert_eq!(
            err("1e+"),
            "JSON invalid number: expected exponent digits at offset 3"
        );
        assert_eq!(err("-"), "JSON invalid number at offset 1");
        assert_eq!(err(""), "JSON unexpected end at offset 0");
        assert_eq!(err("[1,]"), "JSON unexpected character ']' at offset 3");
        assert_eq!(err("[1 2]"), "JSON expected ',' or ']' at offset 4");
        assert_eq!(err("{\"a\" 1}"), "JSON expected ':' at offset 6");
        assert_eq!(err("{a:1}"), "JSON expected object key at offset 1");
        assert_eq!(err("nul"), "JSON invalid literal at offset 0");
        assert_eq!(err("1 x"), "JSON trailing characters at offset 2");
        assert_eq!(err("\"abc"), "JSON unterminated string at offset 4");
        assert_eq!(err("\"\\x\""), "JSON bad escape '\\x' at offset 3");
        assert_eq!(err("\"\\u12g4\""), "JSON bad unicode escape at offset 3");
        assert_eq!(err("\"\\u+123\""), "JSON bad unicode escape at offset 3");
        // offsets count UTF-16 units: the emoji is two
        assert_eq!(
            err("[\"\u{1F600}\" x]"),
            "JSON expected ',' or ']' at offset 7"
        );
    }

    #[test]
    fn max_depth() {
        let nest = |n: usize| format!("{}{}", "[".repeat(n), "]".repeat(n));
        assert!(parse(&nest(256)).is_ok());
        assert_eq!(
            err(&nest(257)),
            "JSON nesting deeper than 256 at offset 256"
        );
        let obj = |n: usize| format!("{}1{}", "{\"a\":".repeat(n), "}".repeat(n));
        assert!(parse(&obj(256)).is_ok());
        assert!(parse(&obj(257)).is_err());
    }

    #[test]
    fn strings_and_escapes() {
        assert_eq!(
            parse(r#""a\n\u0041\/""#).unwrap(),
            Value::Str("a\nA/".into())
        );
        assert_eq!(
            parse(r#""\uD83D\uDE00""#).unwrap(),
            Value::Str("\u{1F600}".into())
        );
        // raw control characters inside strings are accepted, as in Java
        assert_eq!(parse("\"a\nb\"").unwrap(), Value::Str("a\nb".into()));
        // a lone surrogate cannot live in a Rust String
        assert_eq!(
            parse(r#""\ud800x""#).unwrap(),
            Value::Str("\u{fffd}x".into())
        );
        // Character.digit accepts fullwidth digits: \u + U+FF10 U+FF10 U+FF14 U+FF11 is "\u0041"
        assert_eq!(
            parse("\"\\u\u{ff10}\u{ff10}\u{ff14}\u{ff11}\"").unwrap(),
            Value::Str("A".into())
        );
    }

    #[test]
    fn object_order_and_duplicates() {
        let v = parse(r#"{"b":1,"a":2,"b":3}"#).unwrap();
        let keys: Vec<_> = v.as_object().unwrap().keys().cloned().collect();
        assert_eq!(keys, ["b", "a"]);
        assert_eq!(v.num("b", 0), 3);
        assert_eq!(write(&v), r#"{"b":3,"a":2}"#);
    }

    #[test]
    fn writer() {
        let v = Value::obj([
            (
                "s",
                Value::from("a\"b\\c\n\t\u{8}\u{c}\u{1}\u{2028}é\u{1F600}"),
            ),
            ("d", Value::Double(1e-5)),
            ("h", Value::Double(100.0)),
            ("big", Value::Double(1e7)),
            ("nan", Value::Double(f64::NAN)),
            ("inf", Value::Double(f64::NEG_INFINITY)),
            ("f", Value::Float(0.1)),
            ("fnan", Value::Float(f32::NAN)),
            ("n", Value::Null),
            ("l", Value::Long(-5)),
            ("arr", Value::array([1.5f32, f32::INFINITY, 2.0])),
            ("ints", Value::array([1, 2, 3])),
            ("e", Value::Object(IndexMap::new())),
            ("ea", Value::Array(vec![])),
        ]);
        assert_eq!(
            write(&v),
            "{\"s\":\"a\\\"b\\\\c\\n\\t\\b\\f\\u0001\\u2028é\u{1F600}\",\"d\":1.0E-5,\"h\":100.0,\"big\":1.0E7,\"nan\":null,\"inf\":null,\
\"f\":0.1,\"fnan\":null,\"n\":null,\"l\":-5,\"arr\":[1.5,null,2.0],\"ints\":[1,2,3],\"e\":{},\"ea\":[]}"
        );
    }

    #[test]
    fn accessors() {
        let v =
            parse(r#"{"o":{"x":1},"l":[1],"s":"t","n":7,"d":2.5,"b":true,"big":1e30}"#).unwrap();
        assert!(v.map("o").is_some() && v.map("l").is_none() && v.map("zz").is_none());
        assert_eq!(v.list("l").unwrap().len(), 1);
        assert_eq!(v.str("s", "?"), "t");
        assert_eq!(v.str("n", "?"), "?");
        assert_eq!(v.num("n", -1), 7);
        assert_eq!(v.num("d", -1), 2);
        assert_eq!(v.num("big", -1), i64::MAX);
        assert_eq!(v.num("s", -1), -1);
        assert_eq!(v.dbl("n", -1.0), 7.0);
        assert_eq!(v.dbl("d", -1.0), 2.5);
        assert!(v.bool("b", false));
        assert!(v.bool("zz", true));
        assert_eq!(Value::Null.str("a", "def"), "def");
    }

    #[test]
    fn parse_object_rejects_other_values() {
        assert_eq!(
            parse_object("[1]").unwrap_err().to_string(),
            "expected a JSON object"
        );
        assert_eq!(parse_object("{\"a\":1}").unwrap().len(), 1);
    }

    #[test]
    fn round_trip_is_stable() {
        let text = r#"{"a":[1,2.5,"x",null,true,{"b":1.0E-5}],"c":-0.0,"d":1.0E22}"#;
        let v = parse(text).unwrap();
        assert_eq!(write(&v), text);
    }
}
