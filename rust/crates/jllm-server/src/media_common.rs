//! Shared helpers of the media HTTP routes: bounded LRU stores (Java `ImageStore` / `VideoStore`), Java's
//! `Base64.getMimeDecoder()`, number parsing and the small error/event shapes of `ImageApi` / `VideoApi`.
#![forbid(unsafe_code)]

use jllm_base::javafmt::{parse_double, parse_long, trim};
use jllm_base::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};

/// A bounded in-memory LRU by count and bytes, in the insertion/access order of Java's
/// `LinkedHashMap(..., accessOrder=true)` (`ImageStore`, `VideoStore`).
pub(crate) struct MediaStore<T> {
    max_entries: usize,
    max_bytes: usize,
    bytes: usize,
    map: HashMap<String, T>,
    order: VecDeque<String>,
    len_of: Box<dyn Fn(&T) -> usize + Send + Sync>,
}

impl<T> MediaStore<T> {
    pub(crate) fn new(max_entries: usize, max_bytes: usize, len_of: impl Fn(&T) -> usize + Send + Sync + 'static) -> Self {
        MediaStore {
            max_entries,
            max_bytes,
            bytes: 0,
            map: HashMap::new(),
            order: VecDeque::new(),
            len_of: Box::new(len_of),
        }
    }

    pub(crate) fn put(&mut self, value: T) -> String {
        let key = random_hex12();
        let len = (self.len_of)(&value);
        if self.map.contains_key(&key) {
            // astronomically unlikely; Java's LinkedHashMap would replace in place
            if let Some(old) = self.map.remove(&key) {
                self.bytes -= (self.len_of)(&old);
            }
            if let Some(p) = self.order.iter().position(|k| k == &key) {
                self.order.remove(p);
            }
        }
        self.map.insert(key.clone(), value);
        self.order.push_back(key.clone());
        self.bytes += len;
        while self.map.len() > self.max_entries || (self.bytes > self.max_bytes && self.map.len() > 1) {
            let Some(oldest) = self.order.pop_front() else { break };
            if let Some(v) = self.map.remove(&oldest) {
                self.bytes -= (self.len_of)(&v);
            }
        }
        key
    }

    pub(crate) fn get(&mut self, id: &str) -> Option<&T> {
        if !self.map.contains_key(id) {
            return None;
        }
        // accessOrder=true: a hit moves the entry to the end
        if let Some(p) = self.order.iter().position(|k| k == id)
            && let Some(k) = self.order.remove(p) {
                self.order.push_back(k);
            }
        self.map.get(id)
    }

}

/// 12 random bytes as 24 lower-case hex digits (Java `HexFormat.of().formatHex(id)`).
fn random_hex12() -> String {
    let mut bytes = [0u8; 12];
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        use std::io::Read;
        let _ = f.read_exact(&mut bytes);
    } else {
        static COUNT: AtomicU64 = AtomicU64::new(0);
        let t = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0)
            ^ ((std::process::id() as u64) << 32)
            ^ COUNT.fetch_add(1, Ordering::Relaxed);
        let mut x = t.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for b in &mut bytes {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            *b = (x >> 24) as u8;
        }
    }
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// A fresh positive random seed in `[0, 2^31)` (Java `ThreadLocalRandom.current().nextLong(0, 1L << 31)`).
pub(crate) fn random_seed() -> i64 {
    let mut b = [0u8; 8];
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        use std::io::Read;
        let _ = f.read_exact(&mut b);
    } else {
        b[..8].copy_from_slice(&std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0)
            .to_le_bytes());
    }
    (u64::from_le_bytes(b) % (1u64 << 31)) as i64
}

/// Java `String.isBlank()`: empty or only Unicode whitespace.
pub(crate) fn is_blank(s: &str) -> bool {
    s.chars().all(|c| c.is_whitespace())
}

/// The `{"error":{"message","type"}}` JSON of the media routes (`Json.write(Json.obj(...))`).
pub(crate) fn error_json(msg: &str, kind: &str) -> String {
    json::write(&Value::obj([(
        "error",
        Value::obj([
            ("message", Value::Str(msg.to_string())),
            ("type", Value::Str(kind.to_string())),
        ]),
    )]))
}

/// `Json.str(body, key, def)` on a parsed object (non-string or absent -> def).
pub(crate) fn jstr<'a>(b: &'a indexmap::IndexMap<String, Value>, key: &str, def: &'a str) -> &'a str {
    match b.get(key) {
        Some(Value::Str(s)) => s,
        _ => def,
    }
}

pub(crate) fn jbool(b: &indexmap::IndexMap<String, Value>, key: &str, def: bool) -> bool {
    match b.get(key) {
        Some(Value::Bool(x)) => *x,
        _ => def,
    }
}

/// `Json.dbl(body, key, def)`.
pub(crate) fn jdbl(b: &indexmap::IndexMap<String, Value>, key: &str, def: f64) -> f64 {
    match b.get(key) {
        Some(Value::Long(n)) => *n as f64,
        Some(Value::Double(d)) => *d,
        Some(Value::Float(f)) => f64::from(*f),
        _ => def,
    }
}

pub(crate) fn jnum(b: &indexmap::IndexMap<String, Value>, key: &str, def: i64) -> i64 {
    match b.get(key) {
        Some(Value::Long(n)) => *n,
        Some(Value::Double(d)) => *d as i64,
        Some(Value::Float(f)) => *f as i64,
        _ => def,
    }
}

/// `ImageApi.num` / `VideoApi.num`: number or string parsed as Java's `Double.parseDouble(trim(s))`.
pub(crate) fn num(
    body: &indexmap::IndexMap<String, Value>,
    key: &str,
    def: f64,
) -> Result<f64, String> {
    match body.get(key) {
        None | Some(Value::Null) => Ok(def),
        Some(Value::Long(n)) => Ok(*n as f64),
        Some(Value::Double(d)) => Ok(*d),
        Some(Value::Float(f)) => Ok(f64::from(*f)),
        Some(Value::Str(s)) => parse_double(trim(s))
            .ok_or_else(|| format!("{key} must be a number")),
        _ => Err(format!("{key} must be a number")),
    }
}

/// Java `Base64.getMimeDecoder().decode(s)`: ignores characters outside the alphabet, padding optional, trailing
/// bits allowed.
pub(crate) fn base64_mime_decode(s: &str) -> Option<Vec<u8>> {
    use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};
    use base64::Engine;
    const MIME: GeneralPurpose = GeneralPurpose::new(
        &base64::alphabet::STANDARD,
        GeneralPurposeConfig::new()
            .with_decode_padding_mode(DecodePaddingMode::Indifferent)
            .with_decode_allow_trailing_bits(true),
    );
    let mut filtered: Vec<u8> = Vec::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b == b'+' || b == b'/' || b == b'=' {
            filtered.push(b);
        }
    }
    MIME.decode(&filtered).ok()
}

/// `ImageApi.decodeField` / `VideoApi.decodeField`: base64 or a data URL; `None` for null/blank.
pub(crate) fn decode_field(v: Option<&Value>, name: &str, allow_list: bool) -> Result<Option<Vec<u8>>, String> {
    let Some(v) = v else { return Ok(None) };
    if v.is_null() {
        return Ok(None);
    }
    if let Value::Array(l) = v {
        if !allow_list {
            return Err(format!("{name} entries must be base64 strings or data URLs"));
        }
        return match l.first() {
            None => Ok(None),
            Some(x) => decode_field(Some(x), name, allow_list),
        };
    }
    let Value::Str(s) = v else {
        return Err(if allow_list {
            format!("{name} must be a base64 string or data URL")
        } else {
            format!("{name} entries must be base64 strings or data URLs")
        });
    };
    if is_blank(s) {
        return Ok(None);
    }
    if s.starts_with("http://") || s.starts_with("https://") {
        return Err(if allow_list {
            format!("{name} as a URL is not supported: send the picture as base64, a data URL or a multipart file")
        } else {
            format!("{name} as a URL is not supported: send the pictures as base64 or data URLs")
        });
    }
    let b64 = match s.find(',') {
        Some(comma) if s.starts_with("data:") => &s[comma + 1..],
        _ => s,
    };
    base64_mime_decode(trim(b64))
        .map(Some)
        .ok_or_else(|| format!("{name} is not valid base64"))
}

/// `Math.round(v * 1000) / 1000.0` as Java does (ties toward +infinity).
pub(crate) fn round3(v: f64) -> f64 {
    (v * 1000.0 + 0.5).floor() / 1000.0
}

/// `Scheduler.Kind.parse` of the diffusion code: only validates the name (the scheduler itself is D3/D4).
pub(crate) fn validate_scheduler(s: &str) -> Result<(), String> {
    let n = s.to_lowercase().replace('-', "_").replace('+', "p").replace(' ', "_");
    match n.as_str() {
        "" | "default" | "euler" | "eulerdiscrete" | "euler_a" | "euler_ancestral" | "eulerancestral"
        | "k_euler_a" | "dpmpp_2m" | "dpmpp2m" | "dpmsolver++" | "dpmsolver_multistep"
        | "dpmpp_2m_k_off" | "dpmpp_2m_karras" | "dpmpp2m_karras" | "karras" | "k_dpmpp_2m" | "ddim" => Ok(()),
        _ => Err(format!(
            "unknown scheduler '{s}' (euler, euler_a, dpmpp_2m, dpmpp_2m_karras, ddim)"
        )),
    }
}

/// Keep `Value` numbers as Java's `Json.write` prints them; helper for optional JSON lookup.
pub(crate) fn map_get<'a>(b: &'a indexmap::IndexMap<String, Value>, key: &str) -> Option<&'a Value> {
    b.get(key).filter(|v| !v.is_null())
}

/// Format a `long`-valued parse of a multipart field (`Long.parseLong(trim(text))`).
pub(crate) fn parse_field_long(text: &str) -> Option<i64> {
    parse_long(trim(text))
}

/// Format a `double`-valued parse of a multipart field (`Double.parseDouble(trim(text))`).
pub(crate) fn parse_field_double(text: &str) -> Option<f64> {
    parse_double(trim(text))
}

