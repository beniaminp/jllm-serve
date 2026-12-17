//! Port of `web/tools/BuiltinTools.java` and `web/tools/Html.java`: the tools that need no MCP server — web search
//! (DuckDuckGo, SearXNG, Brave), `fetch_url` with its private-address rules and redirect checks, the calculator and
//! the clock. Work package W4.
#![forbid(unsafe_code)]

use super::chat_support::{is_java_blank, strip_java};
use super::tools::{Tool, ToolsConfig};
use fancy_regex::Regex;
use indexmap::IndexMap;
use jllm_base::{javafmt, json, Value};
use std::io::Read;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, ToSocketAddrs};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// `BuiltinTools.USER_AGENT`.
pub const USER_AGENT: &str = "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0";

fn regex(pattern: &str) -> Regex {
    Regex::new(pattern).unwrap_or_else(|e| panic!("cannot compile built-in regex {pattern:?}: {e}"))
}

fn captures_ranges(re: &Regex, s: &str) -> Option<Vec<Option<(usize, usize)>>> {
    let caps = re.captures(s).ok().flatten()?;
    let mut out = Vec::new();
    for i in 0..caps.len() {
        out.push(caps.get(i).map(|m| (m.start(), m.end())));
    }
    Some(out)
}

fn group<'a>(s: &'a str, ranges: &[Option<(usize, usize)>], i: usize) -> &'a str {
    ranges.get(i).and_then(|x| *x).map_or("", |(a, b)| &s[a..b])
}

fn find_ranges(re: &Regex, s: &str) -> Vec<(usize, usize)> {
    re.find_iter(s).filter_map(|m| m.ok().map(|m| (m.start(), m.end()))).collect()
}

fn replace_all_literal(re: &Regex, s: &str, replacement: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut last = 0usize;
    for (a, b) in find_ranges(re, s) {
        out.push_str(&s[last..a]);
        out.push_str(replacement);
        last = b;
    }
    out.push_str(&s[last..]);
    out
}

fn is_java_ws(c: char) -> bool {
    super::chat_support::is_java_whitespace(c)
}

fn strip_java_str(s: &str) -> &str {
    strip_java(s)
}

fn truncate_utf16(s: &str, max: usize) -> (String, bool) {
    if s.encode_utf16().count() <= max {
        return (s.to_string(), false);
    }
    let mut out = String::new();
    let mut units = 0usize;
    for c in s.chars() {
        let n = c.len_utf16();
        if units + n > max {
            break;
        }
        out.push(c);
        units += n;
    }
    (out, true)
}

/// `web/tools/Html.java`: just enough HTML handling to turn a page into readable text for a model.
pub struct Html;

fn named_entities() -> &'static IndexMap<&'static str, &'static str> {
    static MAP: std::sync::OnceLock<IndexMap<&'static str, &'static str>> = std::sync::OnceLock::new();
    MAP.get_or_init(|| {
        IndexMap::from([
            ("amp", "&"),
            ("lt", "<"),
            ("gt", ">"),
            ("quot", "\""),
            ("apos", "'"),
            ("nbsp", " "),
            ("ndash", "–"),
            ("mdash", "—"),
            ("hellip", "…"),
            ("laquo", "«"),
            ("raquo", "»"),
            ("lsquo", "‘"),
            ("rsquo", "’"),
            ("ldquo", "“"),
            ("rdquo", "”"),
            ("copy", "©"),
            ("reg", "®"),
            ("trade", "™"),
            ("deg", "°"),
            ("middot", "·"),
            ("times", "×"),
            ("euro", "€"),
            ("pound", "£"),
            ("bull", "•"),
        ])
    })
}

impl Html {
    /// The page's `<title>`, or empty.
    pub fn title(html: &str) -> String {
        let re = regex("(?is)<title[^>]*>(.*?)</title>");
        match captures_ranges(&re, html) {
            Some(c) => Html::clean(group(html, &c, 1)),
            None => String::new(),
        }
    }

    /// Visible text, one paragraph per line; `<main>` or `<article>` when the page has one.
    pub fn to_text(html: &str) -> String {
        let mut body = html.to_string();
        for tag in ["main", "article"] {
            let re = regex(&format!("(?is)<{tag}\\b[^>]*>(.*)</{tag}\\s*>"));
            if let Some(c) = captures_ranges(&re, html) {
                let g = group(html, &c, 1);
                if g.encode_utf16().count() > 500 {
                    body = g.to_string();
                    break;
                }
            }
        }
        let drop_re = regex("(?is)<(script|style|noscript|svg|template|iframe|head|nav|footer|form)\\b[^>]*>.*?</\\1\\s*>|<!--.*?-->");
        body = replace_all_literal(&drop_re, &body, " ");
        let block_re = regex("(?i)</?(p|div|br|li|ul|ol|h[1-6]|tr|table|section|article|main|header|blockquote|pre|hr|dd|dt)\\b[^>]*>");
        body = replace_all_literal(&block_re, &body, "\n");
        let tag_re = regex("(?s)<[^>]*>");
        body = replace_all_literal(&tag_re, &body, "");
        body = Html::decode(&body);
        let ws = regex("[ \\t\\x0B\\f\\r\\u00a0]+");
        let mut out = String::new();
        for line in body.split('\n') {
            let line_spaced = replace_all_literal(&ws, line, " ");
            let t = strip_java_str(&line_spaced);
            if !t.is_empty() {
                out.push_str(t);
                out.push('\n');
            }
        }
        strip_java_str(&out).to_string()
    }

    /// Inline HTML (a title, a snippet) to plain text.
    pub fn clean(fragment: &str) -> String {
        let tag_re = regex("(?s)<[^>]*>");
        let decoded = Html::decode(&replace_all_literal(&tag_re, fragment, ""));
        let ws = regex("[ \\t\\n\\x0B\\f\\r]+");
        strip_java_str(&replace_all_literal(&ws, &decoded, " ")).to_string()
    }

    pub fn decode(s: &str) -> String {
        let re = regex("&(#x?[0-9A-Fa-f]+|[A-Za-z]+);");
        let mut out = String::new();
        let mut last = 0usize;
        for (a, b) in find_ranges(&re, s) {
            out.push_str(&s[last..a]);
            let matched = &s[a..b];
            let Some(c) = captures_ranges(&re, matched) else {
                out.push_str(matched);
                last = b;
                continue;
            };
            let e = group(matched, &c, 1);
            let rep = if let Some(rest) = e.strip_prefix('#') {
                let parsed = if let Some(hex) = rest.strip_prefix('x').or_else(|| rest.strip_prefix('X')) {
                    u32::from_str_radix(hex, 16).ok()
                } else {
                    rest.parse::<u32>().ok()
                };
                match parsed {
                    Some(cp) if cp <= 0x10_FFFF => match char::from_u32(cp) {
                        Some(ch) => ch.to_string(),
                        None => matched.to_string(),
                    },
                    _ => matched.to_string(),
                }
            } else {
                named_entities()
                    .get(e.to_lowercase().as_str())
                    .map_or_else(|| matched.to_string(), |v| (*v).to_string())
            };
            out.push_str(&rep);
            last = b;
        }
        out.push_str(&s[last..]);
        out
    }
}

// ------------------------------------------------------------------ JSON argument helpers (Json.str / Json.num)

pub(crate) fn arg_str<'a>(args: &'a IndexMap<String, Value>, key: &str, def: &'a str) -> &'a str {
    match args.get(key) {
        Some(Value::Str(s)) => s.as_str(),
        _ => def,
    }
}

pub(crate) fn arg_num(args: &IndexMap<String, Value>, key: &str, def: i64) -> i64 {
    match args.get(key) {
        Some(Value::Long(n)) => *n,
        Some(Value::Double(d)) => *d as i64,
        Some(Value::Float(f)) => *f as i64,
        _ => def,
    }
}

#[allow(dead_code)]
pub(crate) fn arg_dbl(args: &IndexMap<String, Value>, key: &str, def: f64) -> f64 {
    match args.get(key) {
        Some(Value::Long(n)) => *n as f64,
        Some(Value::Double(d)) => *d,
        Some(Value::Float(f)) => f64::from(*f),
        _ => def,
    }
}

#[allow(dead_code)]
pub(crate) fn arg_bool(args: &IndexMap<String, Value>, key: &str, def: bool) -> bool {
    match args.get(key) {
        Some(Value::Bool(b)) => *b,
        _ => def,
    }
}

/// `Json.str(o, key, null)`: only a JSON string counts, else `None`.
#[allow(dead_code)]
pub(crate) fn arg_str_null(args: &IndexMap<String, Value>, key: &str) -> Option<String> {
    match args.get(key) {
        Some(Value::Str(s)) => Some(s.clone()),
        _ => None,
    }
}

fn schema(props: &[(&str, &str, &str, bool)]) -> Value {
    let mut properties = IndexMap::new();
    let mut required = Vec::new();
    for (name, ty, desc, req) in props {
        properties.insert(
            (*name).to_string(),
            Value::obj([("type", Value::Str((*ty).to_string())), ("description", Value::Str((*desc).to_string()))]),
        );
        if *req {
            required.push(Value::Str((*name).to_string()));
        }
    }
    Value::obj([
        ("type", Value::Str("object".into())),
        ("properties", Value::Object(properties)),
        ("required", Value::Array(required)),
    ])
}

// ------------------------------------------------------------------ HTTP

struct HttpResponse {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl HttpResponse {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

fn http_agent(timeout: Duration) -> ureq::Agent {
    ureq::Agent::config_builder()
        .max_redirects(0)
        .http_status_as_error(false)
        .timeout_connect(Some(Duration::from_secs(10)))
        .timeout_global(Some(timeout))
        .build()
        .into()
}

fn ureq_error_message(e: &ureq::Error) -> String {
    e.to_string()
}

fn send(
    method: &str,
    url: &str,
    headers: &[(&str, &str)],
    body: Option<&str>,
    timeout: Duration,
    max_bytes: Option<usize>,
) -> Result<HttpResponse, String> {
    let agent = http_agent(timeout);
    let mut r = match method {
        "GET" => {
            let mut req = agent.get(url);
            for (k, v) in headers {
                req = req.header(*k, *v);
            }
            req.call()
        }
        "POST" => {
            let mut req = agent.post(url);
            for (k, v) in headers {
                req = req.header(*k, *v);
            }
            req.send(body.unwrap_or("").as_bytes())
        }
        _ => return Err(format!("unsupported method {method}")),
    }
    .map_err(|e| ureq_error_message(&e))?;
    let status = r.status().as_u16();
    let mut hs = Vec::new();
    for (name, value) in r.headers().iter() {
        if let Ok(v) = value.to_str() {
            hs.push((name.as_str().to_string(), v.to_string()));
        }
    }
    let mut bytes = Vec::new();
    if let Some(limit) = max_bytes {
        r.body_mut()
            .as_reader()
            .take(limit as u64)
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
    } else {
        r.body_mut()
            .as_reader()
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
    }
    Ok(HttpResponse { status, headers: hs, body: bytes })
}

// ------------------------------------------------------------------ URI handling for fetch_url

/// The parts of a URL the fetch rules need (the subset of `java.net.URI` they use).
#[derive(Clone, Debug)]
struct FetchUri {
    raw: String,
    scheme: String,
    host: Option<String>,
    authority_end: usize,
}

impl FetchUri {
    fn parse(url: &str) -> Result<FetchUri, String> {
        let raw = url.to_string();
        for (i, c) in raw.char_indices() {
            if c.is_ascii_control() || c == ' ' || "\"<>\\^`{|}".contains(c) {
                return Err(format!("Illegal character in URL at index {i}: {raw}"));
            }
        }
        let scheme_end = raw.find(':').filter(|&i| {
            i > 0
                && raw.as_bytes()[0].is_ascii_alphabetic()
                && raw[..i].bytes().all(|b| b.is_ascii_alphanumeric() || b"+-.".contains(&b))
        });
        let (scheme, rest_at) = match scheme_end {
            Some(i) => (raw[..i].to_ascii_lowercase(), i + 1),
            None => (String::new(), 0),
        };
        let rest = &raw[rest_at..];
        let (host, authority_end) = if let Some(after) = rest.strip_prefix("//") {
            let end = after.find(['/', '?', '#']).unwrap_or(after.len());
            let auth = &after[..end];
            let hostport = auth.rsplit_once('@').map_or(auth, |(_, h)| h);
            let host = if let Some(open) = hostport.find('[') {
                hostport.find(']').map(|close| hostport[open..=close].to_string())
            } else {
                let h = match hostport.rsplit_once(':') {
                    Some((h, port)) if port.bytes().all(|b| b.is_ascii_digit()) => h,
                    _ => hostport,
                };
                (!h.is_empty()).then(|| h.to_string())
            };
            (host, rest_at + 2 + end)
        } else {
            (None, rest_at)
        };
        Ok(FetchUri { raw, scheme, host, authority_end })
    }

    fn resolve(&self, reference: &str) -> Result<FetchUri, String> {
        let r = reference.trim();
        if let Ok(u) = FetchUri::parse(r)
            && !u.scheme.is_empty()
        {
            return Ok(u);
        }
        let base_auth = &self.raw[..self.authority_end];
        if let Some(rest) = r.strip_prefix("//") {
            return FetchUri::parse(&format!("{}://{rest}", self.scheme));
        }
        let path_and_more = &self.raw[self.authority_end..];
        let base_path_end = path_and_more.find(['?', '#']).unwrap_or(path_and_more.len());
        let base_path = &path_and_more[..base_path_end];
        let (ref_path_q, _) = r.split_once('#').unwrap_or((r, ""));
        if ref_path_q.starts_with('/') {
            return FetchUri::parse(&format!("{base_auth}{}", remove_dots(ref_path_q)));
        }
        if ref_path_q.is_empty() {
            return FetchUri::parse(&format!("{base_auth}{base_path}"));
        }
        if ref_path_q.starts_with('?') {
            return FetchUri::parse(&format!("{base_auth}{base_path}{ref_path_q}"));
        }
        let dir = &base_path[..base_path.rfind('/').map_or(0, |i| i + 1)];
        let (p, q) = ref_path_q.split_once('?').map_or((ref_path_q, String::new()), |(p, q)| (p, format!("?{q}")));
        let merged = if base_path.is_empty() && self.authority_end > 0 {
            format!("/{p}")
        } else {
            format!("{dir}{p}")
        };
        FetchUri::parse(&format!("{base_auth}{}{q}", remove_dots(&merged)))
    }

    fn as_str(&self) -> &str {
        &self.raw
    }
}

fn remove_dots(path: &str) -> String {
    let mut out: Vec<&str> = Vec::new();
    let abs = path.starts_with('/');
    let trailing = path.ends_with('/') || path.ends_with("/.") || path.ends_with("/..");
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                out.pop();
            }
            s => out.push(s),
        }
    }
    let mut r = String::new();
    if abs {
        r.push('/');
    }
    r.push_str(&out.join("/"));
    if trailing && !r.ends_with('/') {
        r.push('/');
    }
    r
}

fn resolve_host(host: &str) -> Result<Vec<IpAddr>, String> {
    let bare = host.strip_prefix('[').and_then(|h| h.strip_suffix(']')).unwrap_or(host);
    if let Ok(ip) = bare.parse::<IpAddr>() {
        return Ok(vec![ip]);
    }
    (bare, 0u16)
        .to_socket_addrs()
        .map(|it| it.map(|s| s.ip()).collect())
        .map_err(|_| format!("{host}: Name or service not known"))
}

fn is_private_v4(a: Ipv4Addr) -> bool {
    let o = a.octets();
    a.is_loopback()
        || o[0] == 10
        || (o[0] == 172 && (o[1] & 0xF0) == 16)
        || (o[0] == 192 && o[1] == 168)
        || (o[0] == 169 && o[1] == 254)
        || a.is_unspecified()
        || a.is_multicast()
}

fn is_private_v6(a: Ipv6Addr) -> bool {
    let s = a.segments();
    a.is_loopback()
        || a.is_unspecified()
        || a.is_multicast()
        || (s[0] & 0xFFC0) == 0xFE80
        || (s[0] & 0xFFC0) == 0xFEC0
        || (s[0] & 0xFE00) == 0xFC00
}

fn is_private_ip(a: IpAddr) -> bool {
    match a {
        IpAddr::V4(v4) => is_private_v4(v4),
        IpAddr::V6(v6) => match v6.to_ipv4_mapped() {
            Some(v4) => is_private_v4(v4),
            None => is_private_v6(v6),
        },
    }
}

/// `FetchUrl.check`: only http(s), no loopback / private / link-local / multicast hosts unless allowed.
pub fn check_url(url: &str, allow_private: bool) -> Result<(), String> {
    let uri = FetchUri::parse(url)?;
    if uri.scheme != "http" && uri.scheme != "https" {
        return Err("only http and https URLs can be fetched".into());
    }
    let Some(host) = uri.host.as_deref() else {
        return Err("the URL has no host".into());
    };
    if allow_private {
        return Ok(());
    }
    for a in resolve_host(host)? {
        if is_private_ip(a) {
            return Err(format!(
                "{host} is a private address; fetching it is turned off (Tools tab, fetch: allow private addresses)"
            ));
        }
    }
    Ok(())
}

// ------------------------------------------------------------------ web search

/// A search result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResultItem {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

/// `BuiltinTools.WebSearch`.
pub struct WebSearch {
    config: std::sync::Arc<ToolsConfig>,
}

impl WebSearch {
    pub fn new(config: std::sync::Arc<ToolsConfig>) -> WebSearch {
        WebSearch { config }
    }
}

impl Tool for WebSearch {
    fn name(&self) -> &str {
        "web_search"
    }
    fn description(&self) -> &str {
        "Search the web. Returns the top results with title, URL and a snippet. Use it for current events, facts you are unsure about and anything after your training data; then fetch_url a result to read it."
    }
    fn parameters(&self) -> Value {
        schema(&[
            ("query", "string", "the search query", true),
            ("max_results", "integer", "how many results (default 5)", false),
        ])
    }
    fn source(&self) -> &str {
        "builtin"
    }
    fn call(&self, args: &IndexMap<String, Value>) -> Result<String, String> {
        let q = strip_java(arg_str(args, "query", "")).to_string();
        if q.is_empty() {
            return Err("query is required".into());
        }
        let cfg = self.config.general().search;
        let max = 20i64.min(1i64.max(arg_num(args, "max_results", i64::from(cfg.max_results)))) as i32;
        let results = search(&q, max, &cfg)?;
        if results.is_empty() {
            return Ok(format!("No results for: {q}"));
        }
        let mut sb = format!("Results for: {q}\n");
        for (i, r) in results.iter().enumerate() {
            sb.push_str(&format!("\n{}. {}\n   {}\n", i + 1, r.title, r.url));
            if !r.snippet.is_empty() {
                sb.push_str(&format!("   {}\n", r.snippet));
            }
        }
        Ok(strip_java(&sb).to_string())
    }
}

fn search(q: &str, max: i32, cfg: &super::tools::Search) -> Result<Vec<ResultItem>, String> {
    let provider = cfg.provider.as_str();
    if provider == "searxng" || (provider == "auto" && !is_java_blank(&cfg.searxng_url)) {
        return searxng(q, max, &cfg.searxng_url);
    }
    if provider == "brave" || (provider == "auto" && !is_java_blank(&cfg.brave_api_key)) {
        return brave(q, max, &cfg.brave_api_key);
    }
    duck_duck_go(q, max)
}

fn form_encode(s: &str) -> String {
    const UNRESERVED: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.-*_";
    let mut out = String::new();
    for &b in s.as_bytes() {
        if UNRESERVED.contains(&b) {
            out.push(b as char);
        } else if b == b' ' {
            out.push('+');
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn percent_decode_form(s: &str) -> Result<String, String> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    let hex = |c: u8| -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    };
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'+' {
            out.push(b' ');
            i += 1;
        } else if b == b'%' {
            if i + 2 >= bytes.len() {
                return Err("URLDecoder: Incomplete trailing escape (%) pattern".to_string());
            }
            let Some(h) = hex(bytes[i + 1]) else {
                return Err(format!("URLDecoder: Illegal hex characters in escape (%) pattern - Error at index {}: \"{}\"", i, &s[i..(i + 3).min(s.len())]));
            };
            let Some(l) = hex(bytes[i + 2]) else {
                return Err(format!("URLDecoder: Illegal hex characters in escape (%) pattern - Error at index {}: \"{}\"", i + 1, &s[(i + 1)..(i + 3).min(s.len())]));
            };
            out.push(h * 16 + l);
            i += 3;
        } else {
            out.push(b);
            i += 1;
        }
    }
    Ok(String::from_utf8_lossy(&out).into_owned())
}

fn duck_duck_go(q: &str, max: i32) -> Result<Vec<ResultItem>, String> {
    let mut problems: Vec<String> = Vec::new();
    let post_body = format!("q={}&kl=wt-wt", form_encode(q));
    let html_url = "https://html.duckduckgo.com/html/";
    match send(
        "POST",
        html_url,
        &[
            ("User-Agent", USER_AGENT),
            ("Content-Type", "application/x-www-form-urlencoded"),
            ("Accept", "text/html"),
            ("Accept-Language", "en-US,en;q=0.7"),
        ],
        Some(&post_body),
        Duration::from_secs(20),
        None,
    ) {
        Ok(r) => {
            let res = parse_duck_duck_go_html(&r.text(), max);
            if !res.is_empty() {
                return Ok(res);
            }
            problems.push(format!(
                "html: HTTP {}{}",
                r.status,
                if r.text().contains("anomaly") { " (bot check)" } else { ", no results" }
            ));
        }
        Err(e) => problems.push(format!("html: {e}")),
    }
    let lite_url = format!("https://lite.duckduckgo.com/lite/?q={}", form_encode(q));
    match send(
        "GET",
        &lite_url,
        &[("User-Agent", USER_AGENT)],
        None,
        Duration::from_secs(20),
        None,
    ) {
        Ok(r) => {
            let res = parse_duck_duck_go_lite(&r.text(), max);
            if !res.is_empty() {
                return Ok(res);
            }
            problems.push(format!("lite: HTTP {}", r.status));
        }
        Err(e) => problems.push(format!("lite: {e}")),
    }
    let instant_url = format!(
        "https://api.duckduckgo.com/?format=json&no_html=1&skip_disambig=1&q={}",
        form_encode(q)
    );
    let r = send(
        "GET",
        &instant_url,
        &[("User-Agent", USER_AGENT)],
        None,
        Duration::from_secs(20),
        None,
    )?;
    let res = if r.status == 200 { parse_instant_answer(&r.text(), max)? } else { Vec::new() };
    if res.is_empty() {
        return Err(format!(
            "DuckDuckGo returned no results ({}); configure a SearXNG instance or a Brave API key in the Tools tab for reliable search",
            problems.join("; ")
        ));
    }
    Ok(res)
}

pub(crate) fn parse_duck_duck_go_html(html: &str, max: i32) -> Vec<ResultItem> {
    let mut out = Vec::new();
    let split = regex("(?i)<div class=\"result ");
    let blocks: Vec<&str> = {
        let mut v = Vec::new();
        let mut last = 0usize;
        for (a, b) in find_ranges(&split, html) {
            v.push(&html[last..a]);
            last = b;
        }
        v.push(&html[last..]);
        v
    };
    let link = regex("(?is)<a\\b([^>]*class=\"result__a\"[^>]*)>(.*?)</a>");
    let href = regex("(?i)href=\"([^\"]*)\"");
    let snippet = regex("(?is)class=\"result__snippet\"[^>]*>(.*?)</(?:a|td|div)>");
    for b in blocks.iter().skip(1) {
        if out.len() as i32 >= max {
            break;
        }
        let block = *b;
        if block.starts_with("result--ad") || block.contains("result--ad ") {
            continue;
        }
        let Some(a) = captures_ranges(&link, block) else { continue };
        let a_attrs = group(block, &a, 1);
        let Some(h) = captures_ranges(&href, a_attrs) else { continue };
        let Some(url) = ddg_target(&Html::decode(group(a_attrs, &h, 1))) else { continue };
        let sn = captures_ranges(&snippet, block)
            .map(|s| Html::clean(group(block, &s, 1)))
            .unwrap_or_default();
        out.push(ResultItem {
            title: Html::clean(group(block, &a, 2)),
            url,
            snippet: sn,
        });
    }
    out
}

pub(crate) fn parse_duck_duck_go_lite(html: &str, max: i32) -> Vec<ResultItem> {
    let mut out = Vec::new();
    let a_re = regex("(?is)<a\\b([^>]*class=['\"]result-link['\"][^>]*)>(.*?)</a>");
    let s_re = regex("(?is)<td[^>]*class=['\"]result-snippet['\"][^>]*>(.*?)</td>");
    let href_re = regex("(?i)href=['\"]([^'\"]*)['\"]");
    let mut pos = 0usize;
    let mut snippet_pos = 0usize;
    loop {
        if out.len() as i32 >= max {
            break;
        }
        let Some(rel) = a_re.find(&html[pos..]).ok().flatten() else { break };
        let (a_start, a_end) = (pos + rel.start(), pos + rel.end());
        let link_s = &html[a_start..a_end];
        pos = a_end;
        let Some(a) = captures_ranges(&a_re, link_s) else { continue };
        let attrs = group(link_s, &a, 1);
        let url = captures_ranges(&href_re, attrs)
            .map(|h| group(attrs, &h, 1))
            .and_then(|u| ddg_target(&Html::decode(u)));
        let snippet = match s_re.find(&html[snippet_pos..]).ok().flatten() {
            Some(m) => {
                let abs_start = snippet_pos + m.start();
                let abs_end = snippet_pos + m.end();
                snippet_pos = abs_end;
                let matched = &html[abs_start..abs_end];
                captures_ranges(&s_re, matched).map(|c| Html::clean(group(matched, &c, 1))).unwrap_or_default()
            }
            None => String::new(),
        };
        if let Some(url) = url {
            out.push(ResultItem { title: Html::clean(group(link_s, &a, 2)), url, snippet });
        }
    }
    out
}

pub(crate) fn parse_instant_answer(json_text: &str, max: i32) -> Result<Vec<ResultItem>, String> {
    let o = json::parse_object(json_text).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    let abs = arg_str(&o, "AbstractText", "");
    if !abs.is_empty() {
        out.push(ResultItem {
            title: arg_str(&o, "Heading", "Summary").to_string(),
            url: arg_str(&o, "AbstractURL", "").to_string(),
            snippet: abs.to_string(),
        });
    }
    let answer = arg_str(&o, "Answer", "");
    if !answer.is_empty() {
        out.push(ResultItem { title: "Instant answer".into(), url: String::new(), snippet: answer.to_string() });
    }
    if let Some(Value::Array(topics)) = o.get("RelatedTopics") {
        for t in topics {
            if out.len() as i32 >= max {
                break;
            }
            let Value::Object(tm) = t else { continue };
            let text = arg_str(tm, "Text", "");
            if !text.is_empty() {
                let title = if text.encode_utf16().count() > 80 {
                    format!("{}…", truncate_utf16(text, 80).0)
                } else {
                    text.to_string()
                };
                out.push(ResultItem {
                    title,
                    url: arg_str(tm, "FirstURL", "").to_string(),
                    snippet: text.to_string(),
                });
            }
        }
    }
    Ok(out)
}

/// DuckDuckGo wraps result links in `//duckduckgo.com/l/?uddg=<target>`; ads go to y.js.
pub(crate) fn ddg_target(href: &str) -> Option<String> {
    let href = if href.starts_with("//") { format!("https:{href}") } else { href.to_string() };
    if let Some(u) = href.find("uddg=") {
        let v = &href[u + 5..];
        let part = match v.find('&') {
            Some(amp) => &v[..amp],
            None => v,
        };
        return percent_decode_form(part).ok();
    }
    if href.contains("duckduckgo.com/y.js") {
        return None;
    }
    if href.starts_with("http") { Some(href) } else { None }
}

fn searxng(q: &str, max: i32, base: &str) -> Result<Vec<ResultItem>, String> {
    if is_java_blank(base) {
        return Err("no SearXNG URL is configured (Tools tab)".into());
    }
    let base_trim = base.trim_end_matches('/');
    let url = format!("{base_trim}/search?format=json&q={}", form_encode(q));
    let r = send(
        "GET",
        &url,
        &[("User-Agent", USER_AGENT), ("Accept", "application/json")],
        None,
        Duration::from_secs(20),
        None,
    )?;
    if r.status != 200 {
        return Err(format!(
            "SearXNG returned HTTP {}{}",
            r.status,
            if r.status == 403 { " (enable the json format under search.formats in its settings.yml)" } else { "" }
        ));
    }
    let body = r.text();
    if !strip_java(&body).starts_with('{') && !body.trim_start().starts_with('{') {
        return Err(format!(
            "SearXNG at {base} did not answer in JSON: add json to search.formats in its settings.yml (most public instances turn it off; a local one is a single docker run)"
        ));
    }
    let o = json::parse_object(&body).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    if let Some(Value::Array(results)) = o.get("results") {
        for item in results {
            if out.len() as i32 >= max {
                break;
            }
            let Value::Object(m) = item else { continue };
            out.push(ResultItem {
                title: arg_str(m, "title", "").to_string(),
                url: arg_str(m, "url", "").to_string(),
                snippet: arg_str(m, "content", "").to_string(),
            });
        }
    }
    Ok(out)
}

fn brave(q: &str, max: i32, key: &str) -> Result<Vec<ResultItem>, String> {
    if is_java_blank(key) {
        return Err("no Brave Search API key is configured (Tools tab)".into());
    }
    let url = format!("https://api.search.brave.com/res/v1/web/search?count={max}&q={}", form_encode(q));
    let r = send(
        "GET",
        &url,
        &[("Accept", "application/json"), ("X-Subscription-Token", key)],
        None,
        Duration::from_secs(20),
        None,
    )?;
    if r.status != 200 {
        return Err(format!("Brave Search returned HTTP {}", r.status));
    }
    let o = json::parse_object(&r.text()).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    let web = o.get("web").and_then(Value::as_object);
    if let Some(Value::Array(results)) = web.and_then(|w| w.get("results")) {
        for item in results {
            if out.len() as i32 >= max {
                break;
            }
            let Value::Object(m) = item else { continue };
            out.push(ResultItem {
                title: Html::clean(arg_str(m, "title", "")),
                url: arg_str(m, "url", "").to_string(),
                snippet: Html::clean(arg_str(m, "description", "")),
            });
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------ fetch_url

/// `BuiltinTools.FetchUrl`.
pub struct FetchUrl {
    config: std::sync::Arc<ToolsConfig>,
}

impl FetchUrl {
    pub fn new(config: std::sync::Arc<ToolsConfig>) -> FetchUrl {
        FetchUrl { config }
    }
}

const MAX_FETCH_BYTES: usize = 3 << 20;

fn charset_from_content_type(ty: &str) -> String {
    let re = regex("charset=([\\w-]+)");
    match captures_ranges(&re, ty) {
        Some(c) => group(ty, &c, 1).to_ascii_lowercase(),
        None => "utf-8".into(),
    }
}

fn decode_charset(bytes: &[u8], charset: &str) -> String {
    match charset {
        "utf-8" | "utf8" | "us-ascii" | "ascii" => String::from_utf8_lossy(bytes).into_owned(),
        "iso-8859-1" | "latin1" | "iso8859-1" | "l1" => bytes.iter().map(|&b| b as char).collect(),
        "windows-1252" | "cp1252" => bytes
            .iter()
            .map(|&b| match b {
                0x80 => '€',
                0x82 => '‚',
                0x83 => 'ƒ',
                0x84 => '„',
                0x85 => '…',
                0x86 => '†',
                0x87 => '‡',
                0x88 => 'ˆ',
                0x89 => '‰',
                0x8A => 'Š',
                0x8B => '‹',
                0x8C => 'Œ',
                0x8E => 'Ž',
                0x91 => '‘',
                0x92 => '’',
                0x93 => '“',
                0x94 => '”',
                0x95 => '•',
                0x96 => '–',
                0x97 => '—',
                0x98 => '˜',
                0x99 => '™',
                0x9A => 'š',
                0x9B => '›',
                0x9C => 'œ',
                0x9E => 'ž',
                0x9F => 'Ÿ',
                other => other as char,
            })
            .collect(),
        _ => String::from_utf8_lossy(bytes).into_owned(),
    }
}

impl Tool for FetchUrl {
    fn name(&self) -> &str {
        "fetch_url"
    }
    fn description(&self) -> &str {
        "Fetch a web page (http or https) and return its title and readable text."
    }
    fn parameters(&self) -> Value {
        schema(&[
            ("url", "string", "the address of the page", true),
            ("max_chars", "integer", "truncate the text to this many characters", false),
        ])
    }
    fn source(&self) -> &str {
        "builtin"
    }
    fn call(&self, args: &IndexMap<String, Value>) -> Result<String, String> {
        let cfg = self.config.general().fetch;
        let url = strip_java(arg_str(args, "url", "")).to_string();
        let max_chars = (200i64).max(i64::from(cfg.max_chars).min(arg_num(args, "max_chars", i64::from(cfg.max_chars)))) as usize;
        let mut uri = FetchUri::parse(&url).map_err(|e| e.to_string())?;
        let mut last: Option<HttpResponse> = None;
        for _hop in 0..6 {
            check_url(uri.as_str(), cfg.allow_private_addresses)?;
            let r = send(
                "GET",
                uri.as_str(),
                &[
                    ("User-Agent", USER_AGENT),
                    ("Accept", "text/html,application/xhtml+xml,text/plain,application/json;q=0.9,*/*;q=0.5"),
                ],
                None,
                Duration::from_secs(30),
                Some(MAX_FETCH_BYTES),
            )?;
            let sc = r.status;
            if (300..400).contains(&sc)
                && let Some(loc) = r.header("location").map(str::to_string)
            {
                uri = uri.resolve(&loc).map_err(|e| e.to_string())?;
                continue;
            }
            last = Some(r);
            break;
        }
        let Some(r) = last else { return Err("too many redirects".into()) };
        if (300..400).contains(&r.status) {
            return Err("too many redirects".into());
        }
        if r.status >= 400 {
            return Err(format!("HTTP {} from {}", r.status, uri.as_str()));
        }
        let ty = r.header("content-type").unwrap_or("text/html").to_lowercase();
        let cs = charset_from_content_type(&ty);
        let body = decode_charset(&r.body, &cs);
        let (title, mut text) = if ty.contains("html") || ty.contains("xml") {
            (Html::title(&body), Html::to_text(&body))
        } else if ty.starts_with("text/") || ty.contains("json") {
            (String::new(), body)
        } else {
            return Err(format!("unsupported content type {ty} at {}", uri.as_str()));
        };
        let (cut_text, cut) = truncate_utf16(&text, max_chars);
        text = cut_text;
        let prefix = if title.is_empty() { String::new() } else { format!("Title: {title}\n") };
        let suffix = if cut { format!("\n\n[truncated at {max_chars} characters]") } else { String::new() };
        Ok(format!("{prefix}URL: {}\n\n{text}{suffix}", uri.as_str()))
    }
}

// ------------------------------------------------------------------ calculator

/// `BuiltinTools.Calculator`.
pub struct Calculator;

fn java_round(x: f64) -> i64 {
    if x.is_nan() {
        return 0;
    }
    if x >= i64::MAX as f64 {
        return i64::MAX;
    }
    if x <= i64::MIN as f64 {
        return i64::MIN;
    }
    (x + 0.5).floor() as i64
}

struct Expr {
    s: Vec<char>,
    pos: usize,
}

impl Expr {
    fn new(s: &str) -> Expr {
        let replaced = s.replace('×', "*").replace('÷', "/").replace("**", "^");
        Expr { s: replaced.chars().collect(), pos: 0 }
    }

    fn parse(&mut self) -> Result<f64, String> {
        let v = self.sum()?;
        self.skip();
        if self.pos < self.s.len() {
            return Err(format!("unexpected '{}' at position {}", self.s[self.pos], self.pos));
        }
        Ok(v)
    }

    fn skip(&mut self) {
        while self.pos < self.s.len() && is_java_ws(self.s[self.pos]) {
            self.pos += 1;
        }
    }

    fn eat(&mut self, c: char) -> bool {
        self.skip();
        if self.pos < self.s.len() && self.s[self.pos] == c {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, c: char) -> Result<(), String> {
        if !self.eat(c) {
            return Err(format!("expected '{c}' at position {}", self.pos));
        }
        Ok(())
    }

    fn sum(&mut self) -> Result<f64, String> {
        let mut v = self.product()?;
        loop {
            if self.eat('+') {
                v += self.product()?;
            } else if self.eat('-') {
                v -= self.product()?;
            } else {
                return Ok(v);
            }
        }
    }

    fn product(&mut self) -> Result<f64, String> {
        let mut v = self.unary()?;
        loop {
            if self.eat('*') {
                v *= self.unary()?;
            } else if self.eat('/') {
                v /= self.unary()?;
            } else if self.eat('%') {
                v %= self.unary()?;
            } else {
                return Ok(v);
            }
        }
    }

    fn unary(&mut self) -> Result<f64, String> {
        if self.eat('-') {
            return Ok(-self.unary()?);
        }
        if self.eat('+') {
            return self.unary();
        }
        self.power()
    }

    fn power(&mut self) -> Result<f64, String> {
        let base = self.atom()?;
        if self.eat('^') { Ok(base.powf(self.unary()?)) } else { Ok(base) }
    }

    fn atom(&mut self) -> Result<f64, String> {
        self.skip();
        if self.eat('(') {
            let v = self.sum()?;
            self.expect(')')?;
            return Ok(v);
        }
        let start = self.pos;
        let is_digit = |c: char| c.is_numeric();
        if self.pos < self.s.len() && (is_digit(self.s[self.pos]) || self.s[self.pos] == '.') {
            while self.pos < self.s.len()
                && (is_digit(self.s[self.pos])
                    || self.s[self.pos] == '.'
                    || self.s[self.pos] == '_'
                    || ((self.s[self.pos] == 'e' || self.s[self.pos] == 'E')
                        && self.pos + 1 < self.s.len()
                        && (is_digit(self.s[self.pos + 1])
                            || self.s[self.pos + 1] == '-'
                            || self.s[self.pos + 1] == '+')))
            {
                if self.s[self.pos] == 'e' || self.s[self.pos] == 'E' {
                    self.pos += 1;
                }
                self.pos += 1;
            }
            let tok: String = self.s[start..self.pos].iter().collect::<String>().replace('_', "");
            return tok.parse::<f64>().map_err(|_| format!("For input string: \"{tok}\""));
        }
        while self.pos < self.s.len() && (self.s[self.pos].is_alphabetic() || is_digit(self.s[self.pos])) {
            self.pos += 1;
        }
        let name: String = self.s[start..self.pos].iter().collect::<String>().to_lowercase();
        if name.is_empty() {
            return Err(if self.pos < self.s.len() {
                format!("unexpected '{}' at position {}", self.s[self.pos], self.pos)
            } else {
                "unexpected end of expression".into()
            });
        }
        if name == "pi" {
            return Ok(std::f64::consts::PI);
        }
        if name == "e" {
            return Ok(std::f64::consts::E);
        }
        self.expect('(')?;
        let mut a: Vec<f64> = Vec::new();
        if !self.eat(')') {
            loop {
                a.push(self.sum()?);
                if !self.eat(',') {
                    break;
                }
            }
            self.expect(')')?;
        }
        Expr::apply(&name, &a)
    }

    fn apply(f: &str, a: &[f64]) -> Result<f64, String> {
        let need = |n: usize| -> Result<(), String> {
            if a.len() != n {
                return Err(format!("{f} takes {n} argument{}", if n == 1 { "" } else { "s" }));
            }
            Ok(())
        };
        match f {
            "min" | "max" => {
                if a.is_empty() {
                    return Err(format!("{f} needs arguments"));
                }
                let mut m = a[0];
                for &x in &a[1..] {
                    if f == "min" {
                        m = if m.is_nan() || x.is_nan() { f64::NAN } else if m < x { m } else { x };
                    } else {
                        m = if m.is_nan() || x.is_nan() { f64::NAN } else if m > x { m } else { x };
                    }
                }
                return Ok(m);
            }
            "pow" => {
                need(2)?;
                return Ok(a[0].powf(a[1]));
            }
            _ => need(1)?,
        }
        let x = a[0];
        Ok(match f {
            "sqrt" => x.sqrt(),
            "abs" => x.abs(),
            "ln" | "log" => x.ln(),
            "log10" => x.log10(),
            "log2" => x.ln() / std::f64::consts::LN_2,
            "exp" => x.exp(),
            "sin" => x.sin(),
            "cos" => x.cos(),
            "tan" => x.tan(),
            "asin" => x.asin(),
            "acos" => x.acos(),
            "atan" => x.atan(),
            "floor" => x.floor(),
            "ceil" => x.ceil(),
            "round" => java_round(x) as f64,
            _ => return Err(format!("unknown function {f}")),
        })
    }
}

impl Tool for Calculator {
    fn name(&self) -> &str {
        "calculator"
    }
    fn description(&self) -> &str {
        "Evaluate an arithmetic expression exactly, e.g. \"(17.5 * 3) / 4 + sqrt(2)^3\". Supports + - * / % ^, parentheses, sqrt, abs, ln, log10, log2, exp, sin, cos, tan, asin, acos, atan, floor, ceil, round, min, max, pow, pi, e."
    }
    fn parameters(&self) -> Value {
        schema(&[("expression", "string", "the expression to evaluate", true)])
    }
    fn source(&self) -> &str {
        "builtin"
    }
    fn call(&self, args: &IndexMap<String, Value>) -> Result<String, String> {
        let expr = arg_str(args, "expression", "");
        let v = Expr::new(expr).parse()?;
        let s = if v == v.round() && v.abs() < 1e15 {
            (v as i64).to_string()
        } else {
            javafmt::double_to_string(v)
        };
        Ok(format!("{} = {}", strip_java(expr), s))
    }
}

// ------------------------------------------------------------------ current_time

fn java_offset_string(seconds: i32) -> String {
    if seconds == 0 {
        return "Z".into();
    }
    let sign = if seconds < 0 { '-' } else { '+' };
    let a = seconds.abs();
    let h = a / 3600;
    let m = (a % 3600) / 60;
    let s = a % 60;
    if s == 0 {
        format!("{sign}{h:02}:{m:02}")
    } else {
        format!("{sign}{h:02}:{m:02}:{s:02}")
    }
}

/// Parses a Java `ZoneOffset` literal (`Z`, `+02:00`, `-0530`, `+02`).
fn parse_zone_offset(s: &str) -> Option<(i32, String)> {
    if s == "Z" || s.eq_ignore_ascii_case("z") {
        return Some((0, "Z".into()));
    }
    let b = s.as_bytes();
    if b.is_empty() || (b[0] != b'+' && b[0] != b'-') {
        return None;
    }
    let sign = if b[0] == b'-' { -1 } else { 1 };
    let rest = &s[1..];
    let (h, m, sec) = if let Some((h, m)) = rest.split_once(':') {
        let (m, sec) = match m.split_once(':') {
            Some((m, sec)) => (m, Some(sec)),
            None => (m, None),
        };
        (h, m, sec)
    } else if rest.len() == 2 {
        (rest, "", None)
    } else if rest.len() == 4 {
        (&rest[..2], &rest[2..], None)
    } else if rest.len() == 6 {
        (&rest[..2], &rest[2..4], Some(&rest[4..]))
    } else {
        return None;
    };
    let hh: i32 = h.parse().ok()?;
    let mm: i32 = if m.is_empty() { 0 } else { m.parse().ok()? };
    let ss: i32 = match sec {
        Some(v) => v.parse().ok()?,
        None => 0,
    };
    if hh > 18 || mm > 59 || ss > 59 || (hh == 18 && (mm > 0 || ss > 0)) {
        return None;
    }
    let total = sign * (hh * 3600 + mm * 60 + ss);
    Some((total, java_offset_string(total)))
}

fn zoneinfo_exists(tz: &str) -> bool {
    if tz.is_empty() || tz.starts_with('/') || tz.split('/').any(|p| p == ".." || p == ".") {
        return false;
    }
    for root in ["/usr/share/zoneinfo", "/var/db/timezone/zoneinfo", "/usr/lib/zoneinfo"] {
        if std::path::Path::new(root).join(tz).is_file() {
            return true;
        }
    }
    false
}

/// Resolves a Java `ZoneId.of(name)` to `(display name, offset seconds)`; `Err` is Java's `ZoneRulesException`.
fn resolve_zone(name: &str) -> Result<(String, i32), String> {
    if let Some((offset, _)) = parse_zone_offset(name) {
        return Ok((java_offset_string(offset), offset));
    }
    for prefix in ["UTC", "GMT"] {
        if name == prefix {
            return Ok((prefix.to_string(), 0));
        }
        if let Some(rest) = name.strip_prefix(prefix)
            && let Some((offset, _)) = parse_zone_offset(rest)
        {
            return Ok((format!("{prefix}{}", java_offset_string(offset)), offset));
        }
    }
    if !zoneinfo_exists(name) {
        return Err(format!("Unknown time-zone ID: {name}"));
    }
    let out = std::process::Command::new("date")
        .env("TZ", name)
        .arg("+%z")
        .output()
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(format!("Unknown time-zone ID: {name}"));
    }
    let z = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let offset = parse_zone_offset(&z)
        .map(|(s, _)| s)
        .ok_or_else(|| format!("Unknown time-zone ID: {name}"))?;
    Ok((name.to_string(), offset))
}

fn system_zone() -> (String, i32) {
    let id = if let Ok(tz) = std::env::var("TZ") {
        let t = tz.strip_prefix(':').unwrap_or(&tz).to_string();
        if !t.is_empty() && resolve_zone(&t).is_ok() {
            t
        } else {
            String::new()
        }
    } else if let Ok(link) = std::fs::read_link("/etc/localtime") {
        let p = link.to_string_lossy().into_owned();
        if let Some(i) = p.find("zoneinfo/") {
            p[i + "zoneinfo/".len()..].to_string()
        } else {
            String::new()
        }
    } else {
        String::new()
    };
    let id = if id.is_empty() { "UTC".to_string() } else { id };
    let offset = chrono::Local::now().offset().local_minus_utc();
    (id, offset)
}

fn format_local_datetime(epoch_secs: i64, offset: i32) -> String {
    let dt = chrono::DateTime::<chrono::Utc>::from_timestamp(epoch_secs + i64::from(offset), 0)
        .unwrap_or_else(|| chrono::DateTime::<chrono::Utc>::from_timestamp(0, 0).unwrap());
    let weekdays = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
    let months = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    use chrono::{Datelike, Timelike};
    format!(
        "{}, {} {} {}, {:02}:{:02}:{:02}",
        weekdays[dt.weekday().num_days_from_sunday() as usize],
        dt.day(),
        months[dt.month0() as usize],
        dt.year(),
        dt.hour(),
        dt.minute(),
        dt.second()
    )
}

/// `BuiltinTools.CurrentTime`.
pub struct CurrentTime;

impl Tool for CurrentTime {
    fn name(&self) -> &str {
        "current_time"
    }
    fn description(&self) -> &str {
        "The current date and time, in the server's time zone or a given IANA time zone such as Europe/Paris."
    }
    fn parameters(&self) -> Value {
        schema(&[("timezone", "string", "an IANA time zone (optional)", false)])
    }
    fn source(&self) -> &str {
        "builtin"
    }
    fn call(&self, args: &IndexMap<String, Value>) -> Result<String, String> {
        let tz = arg_str(args, "timezone", "");
        let (zone, offset) = if is_java_blank(tz) {
            system_zone()
        } else {
            match resolve_zone(strip_java(tz)) {
                Ok(v) => v,
                Err(_) => return Err(format!("unknown time zone {tz}")),
            }
        };
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        Ok(format!(
            "{} ({}, UTC{})",
            format_local_datetime(now, offset),
            zone,
            java_offset_string(offset)
        ))
    }
}

/// The four tools of `BuiltinTools.all` (in Java's order).
pub fn builtin_tools(config: std::sync::Arc<ToolsConfig>) -> Vec<std::sync::Arc<dyn Tool>> {
    vec![
        std::sync::Arc::new(WebSearch::new(config.clone())),
        std::sync::Arc::new(FetchUrl::new(config)),
        std::sync::Arc::new(Calculator),
        std::sync::Arc::new(CurrentTime),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(tool: &dyn Tool, args: &[(&str, Value)]) -> Result<String, String> {
        let mut m = IndexMap::new();
        for (k, v) in args {
            m.insert((*k).to_string(), v.clone());
        }
        tool.call(&m)
    }

    #[test]
    fn calculator_matches_java_builtin_tools_test() {
        let c = Calculator;
        assert_eq!(
            call(&c, &[("expression", Value::Str("1234.5 * 678 / 9".into()))]).unwrap(),
            "1234.5 * 678 / 9 = 92999"
        );
        assert!(call(&c, &[("expression", Value::Str("2^3^2".into()))]).unwrap().ends_with("= 512"));
        assert!(call(&c, &[("expression", Value::Str("-2^2".into()))]).unwrap().ends_with("= -4"));
        assert!(call(&c, &[("expression", Value::Str("sqrt(16) + max(1, 7, 3) % 4".into()))]).unwrap().ends_with("= 7"));
        assert!(call(&c, &[("expression", Value::Str("1.5e3 / 3".into()))]).unwrap().ends_with("= 500"));
        assert!(call(&c, &[("expression", Value::Str("round(pi * 100)".into()))]).unwrap().ends_with("= 314"));
        assert!(call(&c, &[("expression", Value::Str("2 +".into()))]).is_err());
        assert!(call(&c, &[("expression", Value::Str("foo(1)".into()))]).is_err());
        assert_eq!(call(&c, &[("expression", Value::Str("(1".into()))]).unwrap_err(), "expected ')' at position 2");
        assert_eq!(call(&c, &[("expression", Value::Str("foo(1)".into()))]).unwrap_err(), "unknown function foo");
        assert_eq!(
            call(&c, &[("expression", Value::Str("pi".into()))]).unwrap(),
            "pi = 3.141592653589793"
        );
    }

    #[test]
    fn duck_duck_go_markup_matches_java() {
        let html = r#"<div class="result results_links results_links_deep result--ad ">
          <a rel="nofollow" class="result__a" href="https://duckduckgo.com/y.js?ad_domain=x">Ad</a></div>
        <div class="result results_links results_links_deep web-result ">
          <div class="links_main links_deep result__body">
            <h2 class="result__title">
              <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fopenjdk.org%2Fjeps%2F508&amp;rut=abc">JEP 508: <b>Vector API</b> (Tenth Incubator)</a>
            </h2>
            <a class="result__snippet" href="//duckduckgo.com/l/?uddg=x">Introduce an API to express &quot;vector&quot; computations&#x2026;</a>
          </div>
        </div>
        <div class="result results_links results_links_deep web-result ">
          <h2 class="result__title"><a class="result__a" rel="nofollow" href="https://example.org/direct">Second</a></h2>
        </div>"#;
        let r = parse_duck_duck_go_html(html, 5);
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].title, "JEP 508: Vector API (Tenth Incubator)");
        assert_eq!(r[0].url, "https://openjdk.org/jeps/508");
        assert_eq!(r[0].snippet, "Introduce an API to express \"vector\" computations…");
        assert_eq!(r[1].url, "https://example.org/direct");

        let lite = "<a rel=\"nofollow\" href=\"//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example%2F\" class='result-link'>A</a><td class='result-snippet'>snippet <b>A</b></td>";
        assert_eq!(
            parse_duck_duck_go_lite(lite, 5),
            vec![ResultItem { title: "A".into(), url: "https://a.example/".into(), snippet: "snippet A".into() }]
        );
    }

    #[test]
    fn html_to_text_matches_java_builtin_tools_test() {
        let page = "<html><head><title>T &amp; U</title><style>x{}</style></head><body><nav>menu</nav><h1>Head</h1><p>One&nbsp;two<br>three</p><script>evil()</script><ul><li>a</li><li>b</li></ul></body></html>";
        assert_eq!(Html::title(page), "T & U");
        assert_eq!(Html::to_text(page), "Head\nOne two\nthree\na\nb");
    }

    #[test]
    fn fetch_refuses_private_addresses_matches_java() {
        assert!(check_url("http://127.0.0.1/", false).unwrap_err().contains("private address"));
        assert!(check_url("http://10.1.2.3/", false).unwrap_err().contains("private address"));
        assert!(check_url("http://[::1]/", false).unwrap_err().contains("private address"));
        assert_eq!(check_url("file:///etc/passwd", true).unwrap_err(), "only http and https URLs can be fetched");
        assert_eq!(check_url("http://127.0.0.1/", true).unwrap(), ());
    }

    #[test]
    fn instant_answer_and_ddg_targets_match_java() {
        let json_text = r#"{"Heading":"Summary","AbstractText":"hello","AbstractURL":"https://x","Answer":"42","RelatedTopics":[{"Text":"topic","FirstURL":"https://t"}]}"#;
        let r = parse_instant_answer(json_text, 5).unwrap();
        assert_eq!(r.len(), 3);
        assert_eq!(r[0].title, "Summary");
        assert_eq!(r[1].title, "Instant answer");
        assert_eq!(r[2].title, "topic");
        assert_eq!(ddg_target("//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example%2F&rut=1").as_deref(), Some("https://a.example/"));
        assert_eq!(ddg_target("https://duckduckgo.com/y.js?ad=1"), None);
        assert_eq!(ddg_target("ftp://x"), None);
        assert_eq!(form_encode("a b+c/é"), "a+b%2Bc%2F%C3%A9");
    }

    #[test]
    fn current_time_formats_zones_and_rejects_bad_ones() {
        let c = CurrentTime;
        let utc = call(&c, &[("timezone", Value::Str("UTC".into()))]).unwrap();
        assert!(utc.contains("(UTC, UTCZ)"), "{utc}");
        let col = call(&c, &[("timezone", Value::Str("Europe/Bucharest".into()))]).unwrap();
        assert!(col.contains("(Europe/Bucharest, UTC+02:00)") || col.contains("(Europe/Bucharest, UTC+03:00)"), "{col}");
        let fixed = call(&c, &[("timezone", Value::Str("+05:30".into()))]).unwrap();
        assert!(fixed.contains("(+05:30, UTC+05:30)"), "{fixed}");
        assert_eq!(call(&c, &[("timezone", Value::Str("Mars/Olympus".into()))]).unwrap_err(), "unknown time zone Mars/Olympus");
    }
}
