//! The console's static files (`jllm-web/src/main/resources/static/`, copied unchanged into `crates/jllm-server/static`
//! and embedded by `build.rs`) with Spring Boot's headers of docs/29 section 29.4:
//!
//! * `Cache-Control: no-cache` on every file;
//! * `Last-Modified` and `304 Not Modified` (no body, no Content-Encoding) for `If-Modified-Since`;
//! * gzip (`Content-Encoding: gzip`, `Vary: Accept-Encoding`) for the HTML / CSS / JavaScript types when the client
//!   accepts it and the file is at least `server.compression.min-response-size` (2048) bytes.
#![forbid(unsafe_code)]

use crate::request::Request;
use crate::response::Response;
use flate2::Compression;
use flate2::write::GzEncoder;
use std::io::{self, Write};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

pub struct Asset {
    pub path: &'static str,
    pub bytes: &'static [u8],
    pub last_modified: u64,
}

include!(concat!(env!("OUT_DIR"), "/static_assets.rs"));

/// `server.compression.min-response-size`.
const MIN_COMPRESSION: usize = 2048;

/// The content types of `server.compression.mime-types` (`text/javscript` as Spring's `MediaTypeFactory` spells `.js`).
const COMPRESSIBLE: [&str; 3] = ["text/html", "text/css", "text/javascript"];

pub fn assets() -> &'static [Asset] {
    EMBEDDED
}

/// `ResourceHttpRequestHandler`: `/` is `index.html`.
pub fn find(path: &str) -> Option<&'static Asset> {
    let rel = if path == "/" { "index.html" } else { path.strip_prefix('/').unwrap_or(path) };
    EMBEDDED.iter().find(|a| a.path == rel)
}

pub fn mime(path: &str) -> &'static str {
    if path.ends_with(".html") {
        "text/html"
    } else if path.ends_with(".css") {
        "text/css"
    } else if path.ends_with(".js") {
        "text/javascript"
    } else if path.ends_with(".json") {
        "application/json"
    } else if path.ends_with(".svg") {
        "image/svg+xml"
    } else {
        "application/octet-stream"
    }
}

/// Whether an `Accept-Encoding` header allows gzip (`gzip` with q > 0; no header or `identity` only = no).
pub fn accepts_gzip(header: Option<&str>) -> bool {
    let Some(h) = header else { return false };
    for part in h.split(',') {
        let mut bits = part.split(';');
        let coding = bits.next().unwrap_or("").trim();
        if coding.eq_ignore_ascii_case("gzip") || coding.eq_ignore_ascii_case("x-gzip") {
            let mut q = 1.0f64;
            for p in bits {
                let p = p.trim();
                if let Some(rest) = p.strip_prefix("q=").or_else(|| p.strip_prefix("Q=")) {
                    q = rest.trim().parse::<f64>().unwrap_or(0.0);
                }
            }
            if q > 0.0 {
                return true;
            }
        }
    }
    false
}

pub fn gzip(bytes: &[u8]) -> io::Result<Vec<u8>> {
    let mut enc = GzEncoder::new(Vec::new(), Compression::new(6));
    enc.write_all(bytes)?;
    enc.finish()
}

/// Days since 1970-01-01 from a civil date (Howard Hinnant's algorithm).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// `EEE, dd MMM yyyy HH:mm:ss GMT` (`HttpHeaders.formatDate`).
pub fn http_date(unix_secs: u64) -> String {
    let secs = unix_secs as i64;
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    let (y, m, d) = civil_from_days(days);
    let (hh, mm, ss) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    const DOW: [&str; 7] = ["Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"];
    const MON: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    let dow = DOW[days.rem_euclid(7) as usize];
    format!("{dow}, {d:02} {} {y:04} {hh:02}:{mm:02}:{ss:02} GMT", MON[(m - 1) as usize])
}

fn month(s: &str) -> Option<i64> {
    const MON: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    MON.iter().position(|m| m.eq_ignore_ascii_case(s)).map(|i| i as i64 + 1)
}

/// Parses an HTTP date (RFC 1123; RFC 850 / asctime are accepted leniently).
pub fn parse_http_date(s: &str) -> Option<u64> {
    let s = s.trim();
    if let Some(rest) = s.split_once(',') {
        let parts: Vec<&str> = rest.1.split_whitespace().collect();
        if parts.len() >= 4 {
            let d: i64 = parts[0].parse().ok()?;
            let m = month(parts[1])?;
            let y: i64 = parts[2].parse().ok()?;
            let t: Vec<&str> = parts[3].split(':').collect();
            let (hh, mm, ss) = (
                t.first()?.parse::<i64>().ok()?,
                t.get(1)?.parse::<i64>().ok()?,
                t.get(2)?.parse::<i64>().ok()?,
            );
            let days = days_from_civil(y, m, d);
            let secs = days * 86400 + hh * 3600 + mm * 60 + ss;
            return u64::try_from(secs).ok();
        }
    }
    // asctime: "Sun Nov  6 08:49:37 1994"
    let parts: Vec<&str> = s.split_whitespace().collect();
    if parts.len() >= 5 {
        let m = month(parts[1])?;
        let d: i64 = parts[2].parse().ok()?;
        let t: Vec<&str> = parts[3].split(':').collect();
        let y: i64 = parts[4].parse().ok()?;
        let (hh, mm, ss) = (
            t.first()?.parse::<i64>().ok()?,
            t.get(1)?.parse::<i64>().ok()?,
            t.get(2)?.parse::<i64>().ok()?,
        );
        let days = days_from_civil(y, m, d);
        let secs = days * 86400 + hh * 3600 + mm * 60 + ss;
        return u64::try_from(secs).ok();
    }
    None
}

/// Compressed assets by source pointer.
type GzipCache = std::sync::Mutex<Vec<(usize, Vec<u8>)>>;

fn cached_gzip(bytes: &'static [u8]) -> io::Result<Vec<u8>> {
    // The table is small (25 files); compress once per asset and keep it for later requests.
    static CACHE: OnceLock<GzipCache> = OnceLock::new();
    let key = bytes.as_ptr() as usize;
    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(Vec::new()));
    if let Some((_, g)) = cache.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(k, _)| *k == key) {
        return Ok(g.clone());
    }
    let g = gzip(bytes)?;
    cache.lock().unwrap_or_else(|e| e.into_inner()).push((key, g.clone()));
    Ok(g)
}

/// Serves a static file when `req.path` names one. Returns `Ok(false)` when it does not.
pub fn serve(req: &Request, res: &mut Response) -> io::Result<bool> {
    let Some(asset) = find(&req.path) else { return Ok(false) };
    if req.method != "GET" && req.method != "HEAD" {
        res.send_str(405, "application/json", &crate::response::error_json("invalid_request_error", "use GET"))?;
        return Ok(true);
    }
    res.header("Cache-Control", "no-cache");
    let last_modified = http_date(asset.last_modified);
    res.header("Last-Modified", &last_modified);
    if let Some(ims) = req.header("if-modified-since")
        && let Some(since) = parse_http_date(ims)
        && asset.last_modified <= since
    {
        res.send_status(304)?;
        return Ok(true);
    }
    let content_type = mime(asset.path);
    let compress = COMPRESSIBLE.contains(&content_type)
        && asset.bytes.len() >= MIN_COMPRESSION
        && accepts_gzip(req.header("accept-encoding"));
    if compress {
        match cached_gzip(asset.bytes) {
            Ok(body) => {
                res.header("Content-Encoding", "gzip");
                res.header("Vary", "Accept-Encoding");
                res.send(200, content_type, &body)?;
            }
            Err(_) => res.send(200, content_type, asset.bytes)?,
        }
    } else {
        res.send(200, content_type, asset.bytes)?;
    }
    Ok(true)
}

/// The current time in milliseconds (for the last-modified of files written by the console).
pub fn now_unix() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_manifest_matches_the_java_static_tree() {
        let assets = assets();
        assert_eq!(assets.len(), 25);
        assert!(find("/").is_some_and(|a| a.path == "index.html"));
        assert!(find("/js/chat.js").is_some_and(|a| a.path == "js/chat.js"));
        assert!(find("/css/vision.css").is_some());
        assert!(find("/nope.js").is_none());
        assert!(find("/../Cargo.toml").is_none());
        assert_eq!(mime("index.html"), "text/html");
        assert_eq!(mime("app.css"), "text/css");
        assert_eq!(mime("js/chat.js"), "text/javascript");
        let total: usize = assets.iter().map(|a| a.bytes.len()).sum();
        assert!(total > 450_000, "the console is about 465 kB, got {total}");
    }

    #[test]
    fn gzip_negotiation_and_dates() {
        assert!(accepts_gzip(Some("gzip, deflate, br")));
        assert!(accepts_gzip(Some("gzip;q=0.5")));
        assert!(!accepts_gzip(Some("gzip;q=0")));
        assert!(!accepts_gzip(Some("br")));
        assert!(!accepts_gzip(None));
        let d = http_date(0);
        assert_eq!(d, "Thu, 01 Jan 1970 00:00:00 GMT");
        assert_eq!(parse_http_date(&d), Some(0));
        assert_eq!(http_date(784111777), "Sun, 06 Nov 1994 08:49:37 GMT");
        assert_eq!(parse_http_date("Sun, 06 Nov 1994 08:49:37 GMT"), Some(784111777));
        assert_eq!(parse_http_date("not a date"), None);
        let g = gzip(b"hello hello hello").unwrap();
        assert_eq!(&g[..2], &[0x1f, 0x8b]);
    }

    #[test]
    fn copy_matches_the_java_web_static_tree_when_present() {
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../jllm-web/src/main/resources/static");
        if !src.is_dir() {
            eprintln!("SKIPPED: {} is absent", src.display());
            return;
        }
        let mut found = Vec::new();
        fn walk(dir: &std::path::Path, base: &std::path::Path, out: &mut Vec<(String, Vec<u8>)>) {
            for e in std::fs::read_dir(dir).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    walk(&p, base, out);
                } else {
                    let rel = p.strip_prefix(base).unwrap().to_string_lossy().replace('\\', "/");
                    out.push((rel, std::fs::read(&p).unwrap()));
                }
            }
        }
        walk(&src, &src, &mut found);
        found.sort_by(|a, b| a.0.cmp(&b.0));
        let embedded: Vec<(String, Vec<u8>)> = assets().iter().map(|a| (a.path.to_string(), a.bytes.to_vec())).collect();
        assert_eq!(embedded.len(), found.len());
        for ((a, ab), (b, bb)) in embedded.iter().zip(found.iter()) {
            assert_eq!(a, b);
            assert_eq!(ab, bb, "{a} differs from jllm-web");
        }
    }
}
