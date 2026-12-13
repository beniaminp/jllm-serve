//! Port of `hub/HuggingFaceHub.java`: downloads model repositories from the Hugging Face Hub.
//!
//! Resumable downloads (HTTP `Range`, the partial `.incomplete` file is re-hashed from disk), SHA-256 verification against
//! the LFS `oid`, `HF_TOKEN` authentication and the `HF_ENDPOINT` mirror override.
//!
//! Every request has a response timeout and every download body has a stall watchdog (no bytes for the timeout counts as
//! a connection failure), so a hung connection is retried instead of blocking forever. Client errors (4xx) are not
//! retried; server errors (5xx), 429 Too Many Requests (honouring `Retry-After`) and I/O failures are retried with
//! back-off, for listings and downloads alike.
//!
//! What is different from Java:
//!
//! * The HTTP client is `ureq` 3 (rustls). Redirects are followed by hand (`max_redirects(0)`, the 3xx response is
//!   returned) so the `Authorization` header is only ever sent to the endpoint's own host, and only over https or to a
//!   loopback mirror; a redirect to the CDN carries no token.
//! * The proxy comes from `ALL_PROXY` / `HTTPS_PROXY` / `HTTP_PROXY` (with `NO_PROXY`) as `ureq` reads them, except that a
//!   loopback host is never proxied. The trusted roots are the PEM bundle named by `SSL_CERT_FILE` (also
//!   `CURL_CA_BUNDLE`, `REQUESTS_CA_BUNDLE`) or else the first system bundle found (`/etc/ssl/certs/ca-certificates.crt`
//!   ...); with neither, the Mozilla roots built into `ureq`. This is what makes the downloader work behind a
//!   TLS-intercepting proxy whose CA is in that bundle (Java: the JVM trust store).
//! * The stall watchdog is a reader thread feeding a channel that the downloader reads with a timeout (Java: a virtual
//!   thread that closes the stream). A body read that never returns leaves its thread blocked until the connection ends;
//!   the downloader has already given up on it.
//! * The free-disk check is `fs4::available_space` (`FileStore.getUsableSpace`).
#![forbid(unsafe_code)]

use jllm_base::{Error, Result, Value, json};
use jllm_formats::safetensors::read_weight_map;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{RecvTimeoutError, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use ureq::tls::{Certificate, PemItem, RootCerts, TlsConfig, parse_pem};

const MAX_REDIRECTS: usize = 10;
const MAX_ATTEMPTS: u32 = 5;
/// Default response / stall timeout.
pub const DEFAULT_TIMEOUT_MILLIS: u64 = 60_000;

fn io_err(msg: impl Into<String>) -> Error {
    Error::Io(std::io::Error::other(msg.into()))
}

/// A file in a repository as reported by the Hub API.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepoFile {
    pub name: String,
    /// -1 when the Hub did not say.
    pub size: i64,
    pub sha256: Option<String>,
}

impl RepoFile {
    pub fn new(name: &str, size: i64, sha256: Option<&str>) -> RepoFile {
        RepoFile { name: name.to_string(), size, sha256: sha256.map(str::to_string) }
    }
}

/// An HTTP response with an unexpected status; 4xx statuses other than 429 are not retried. Wrapped in the `io::Error` of
/// the returned [`Error`]; [`HttpStatusError::of`] finds it again.
#[derive(Debug, Clone)]
pub struct HttpStatusError {
    pub status: u16,
    /// The server's `Retry-After` in milliseconds (429 / 503), 0 when it gave none.
    pub retry_after_millis: u64,
    pub message: String,
}

impl fmt::Display for HttpStatusError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for HttpStatusError {}

impl HttpStatusError {
    /// A failure that will not go away by retrying: a 4xx other than 429 Too Many Requests.
    pub fn is_permanent(&self) -> bool {
        (400..500).contains(&self.status) && self.status != 429
    }

    /// The status error inside `e`, if it is one.
    pub fn of(e: &Error) -> Option<&HttpStatusError> {
        match e {
            Error::Io(io) => io.get_ref().and_then(|s| s.downcast_ref::<HttpStatusError>()),
            _ => None,
        }
    }
}

/// A usage problem with a GGUF source (no such local file; no file, or more than one, fits the requested name /
/// quantization): the message says what to change.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufSelectionError(pub String);

impl fmt::Display for GgufSelectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GgufSelectionError {}

impl From<GgufSelectionError> for Error {
    fn from(e: GgufSelectionError) -> Self {
        Error::Io(std::io::Error::other(e))
    }
}

/// What can go wrong in one request or transfer, for the retry loops.
enum Fail {
    Status(HttpStatusError),
    /// Any other I/O trouble: retried.
    Io(String),
}

impl Fail {
    fn retryable(&self) -> bool {
        match self {
            Fail::Status(s) => !s.is_permanent(),
            Fail::Io(_) => true,
        }
    }

    fn message(&self) -> &str {
        match self {
            Fail::Status(s) => &s.message,
            Fail::Io(m) => m,
        }
    }

    /// Milliseconds to wait before attempt `attempt + 1`: the server's Retry-After, else linear back-off.
    fn backoff_millis(&self, attempt: u32, base: u64) -> u64 {
        match self {
            Fail::Status(s) if s.retry_after_millis > 0 => s.retry_after_millis,
            _ => base * u64::from(attempt),
        }
    }
}

impl From<Fail> for Error {
    fn from(f: Fail) -> Self {
        match f {
            Fail::Status(s) => Error::Io(std::io::Error::other(s)),
            Fail::Io(m) => io_err(m),
        }
    }
}

impl From<std::io::Error> for Fail {
    fn from(e: std::io::Error) -> Self {
        Fail::Io(e.to_string())
    }
}

// ------------------------------------------------------------------ small URL helpers

struct Url {
    scheme: String,
    host: String,
    /// `host[:port]` as written (the part after `//`).
    authority: String,
    /// Path and query, starting with `/` (or empty).
    rest: String,
}

fn parse_url(s: &str) -> Option<Url> {
    let (scheme, after) = s.split_once("://")?;
    let end = after.find(['/', '?', '#']).unwrap_or(after.len());
    let authority = &after[..end];
    let authority = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    let host = if let Some(stripped) = authority.strip_prefix('[') {
        format!("[{}]", stripped.split(']').next()?)
    } else {
        authority.split(':').next()?.to_string()
    };
    if host.is_empty() {
        return None;
    }
    Some(Url { scheme: scheme.to_ascii_lowercase(), host: host.to_ascii_lowercase(), authority: authority.to_string(), rest: after[end..].to_string() })
}

/// `URI.resolve(location)` of what servers send in `Location`: absolute, scheme-relative, absolute-path or relative.
fn resolve_location(base: &str, loc: &str) -> Option<String> {
    if loc.contains("://") {
        return Some(loc.to_string());
    }
    let b = parse_url(base)?;
    if let Some(rest) = loc.strip_prefix("//") {
        return Some(format!("{}://{rest}", b.scheme));
    }
    if loc.starts_with('/') {
        return Some(format!("{}://{}{loc}", b.scheme, b.authority));
    }
    let path = b.rest.split(['?', '#']).next().unwrap_or("");
    let dir = &path[..path.rfind('/').map_or(0, |i| i + 1)];
    let dir = if dir.is_empty() { "/" } else { dir };
    Some(format!("{}://{}{dir}{loc}", b.scheme, b.authority))
}

/// `localhost` or a loopback IP literal: a local mirror, where the token may travel over plain http.
pub fn is_loopback(host: Option<&str>) -> bool {
    let Some(host) = host else { return false };
    let mut h = host.to_ascii_lowercase();
    if h.starts_with('[') && h.ends_with(']') {
        h = h[1..h.len() - 1].to_string();
    }
    h == "localhost" || h.starts_with("127.") || h == "::1" || h == "0:0:0:0:0:0:0:1"
}

/// Encodes one URL path segment as Java's `URLEncoder` plus `+` -> `%20`: a revision such as `refs/pr/1` becomes
/// `refs%2Fpr%2F1`. (`URLEncoder` leaves letters, digits and `.-*_` alone.)
fn encode_segment(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'*' | b'_') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Encodes a repository path, keeping its `/` separators.
fn encode_path(path: &str) -> String {
    path.split('/').map(encode_segment).collect::<Vec<_>>().join("/")
}

fn describe(millis: u64) -> String {
    if millis.is_multiple_of(1000) { format!("{} s", millis / 1000) } else { format!("{millis} ms") }
}

fn truncate(s: &str) -> String {
    if s.chars().count() > 300 { format!("{}...", s.chars().take(300).collect::<String>()) } else { s.to_string() }
}

/// `%.1f` of a number of GB, HALF_UP like Java's `Formatter`.
fn gb(bytes: u64) -> String {
    format!("{:.1}", (bytes as f64 / 1e9 * 10.0 + 0.5).floor() / 10.0)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

// ------------------------------------------------------------------ TLS roots

/// The PEM bundle the environment names, or the first system bundle: the roots to trust (see the module docs).
pub fn ca_bundle_path() -> Option<PathBuf> {
    for var in ["SSL_CERT_FILE", "CURL_CA_BUNDLE", "REQUESTS_CA_BUNDLE"] {
        if let Ok(v) = std::env::var(var)
            && !v.trim().is_empty()
            && Path::new(v.trim()).is_file()
        {
            return Some(PathBuf::from(v.trim()));
        }
    }
    ["/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt", "/etc/ssl/cert.pem", "/etc/ssl/ca-bundle.pem"].iter().map(Path::new).find(|p| p.is_file()).map(Path::to_path_buf)
}

/// The certificates of a PEM bundle (an unparsable item is skipped, as OpenSSL does).
pub fn load_ca_bundle(path: &Path) -> Result<Vec<Certificate<'static>>> {
    let pem = fs::read(path)?;
    let certs: Vec<Certificate<'static>> = parse_pem(&pem)
        .filter_map(|i| match i {
            Ok(PemItem::Certificate(c)) => Some(c),
            _ => None,
        })
        .collect();
    if certs.is_empty() {
        return Err(io_err(format!("{} holds no PEM certificate", path.display())));
    }
    Ok(certs)
}

fn tls_config() -> TlsConfig {
    let roots = match ca_bundle_path().map(|p| load_ca_bundle(&p)) {
        Some(Ok(certs)) => RootCerts::new_with_certs(&certs),
        _ => RootCerts::WebPki,
    };
    TlsConfig::builder().root_certs(roots).build()
}

fn find_token() -> Option<String> {
    for name in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(v) = std::env::var(name)
            && !v.trim().is_empty()
        {
            return Some(v.trim().to_string());
        }
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))?;
    let p = Path::new(&home).join(".cache").join("huggingface").join("token");
    let v = fs::read_to_string(p).ok()?;
    let v = v.trim();
    if v.is_empty() { None } else { Some(v.to_string()) }
}

// ------------------------------------------------------------------ the pure helpers

/// True for the small files every model needs: configs, tokenizer and the shard index.
pub fn is_metadata_file(name: &str) -> bool {
    matches!(name, "config.json" | "generation_config.json" | "tokenizer.json" | "tokenizer_config.json" | "model.safetensors.index.json")
}

/// The weight shards the checkpoint in `dir` consists of: exactly the files named by its `model.safetensors.index.json`
/// when there is one, otherwise `model.safetensors`. Other `.safetensors` files of a repository (consolidated or
/// duplicate checkpoints, adapters) are not part of it and are never downloaded; the converter reads the same set.
pub fn weight_file_names(dir: &Path) -> Result<Vec<String>> {
    let index = dir.join("model.safetensors.index.json");
    if index.is_file() {
        let set: BTreeSet<String> = read_weight_map(&index)?.into_values().collect();
        return Ok(set.into_iter().collect());
    }
    Ok(vec!["model.safetensors".to_string()])
}

/// True for a `.gguf` file that holds a language model (not the `mmproj-*` vision projector).
pub fn is_gguf_model_file(name: &str) -> bool {
    let base = name.rsplit('/').next().unwrap_or(name).to_lowercase();
    base.ends_with(".gguf") && !base.starts_with("mmproj")
}

/// True if a repository has GGUF model files and no safetensors checkpoint (so it can only be loaded as GGUF).
pub fn is_gguf_repo(listing: &[RepoFile]) -> bool {
    let mut gguf = false;
    for f in listing {
        if f.name == "model.safetensors" || f.name == "model.safetensors.index.json" {
            return false;
        }
        gguf |= is_gguf_model_file(&f.name);
    }
    gguf
}

/// `^(.*)-(\d{5})-of-(\d{5})\.gguf$`: the stem and the total of a split part's name.
fn split_part(n: &str) -> Option<(&str, &str)> {
    let base = n.strip_suffix(".gguf")?;
    let len = base.len();
    if len < 15 {
        return None;
    }
    let (stem, tail) = base.split_at(len - 15);
    let b = tail.as_bytes();
    let digits = |s: &[u8]| s.iter().all(u8::is_ascii_digit);
    if b[0] != b'-' || !digits(&b[1..6]) || &b[6..10] != b"-of-" || !digits(&b[10..15]) {
        return None;
    }
    Some((stem, &tail[10..15]))
}

/// The models in `names`: a split model counts once, under its first part. Sorted.
fn gguf_models(names: &[String]) -> BTreeMap<String, Vec<String>> {
    let mut models: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for n in names {
        if !is_gguf_model_file(n) {
            continue;
        }
        let key = match split_part(n) {
            Some((stem, total)) => format!("{stem}-00001-of-{total}.gguf"),
            None => n.clone(),
        };
        models.entry(key).or_default().push(n.clone());
    }
    for v in models.values_mut() {
        v.sort();
    }
    models
}

/// True if the file name carries the quantization label `quant` (`Q4_K_M`) as a whole word, case-insensitively.
pub fn matches_quant(name: &str, quant: &str) -> bool {
    let base = name.rsplit('/').next().unwrap_or(name).to_ascii_lowercase();
    let q = quant.to_ascii_lowercase();
    if q.is_empty() {
        return true;
    }
    let mut from = 0;
    while let Some(i) = base[from..].find(&q) {
        let at = from + i;
        let before_ok = base[..at].chars().next_back().is_none_or(|c| !c.is_ascii_alphanumeric());
        let after_ok = base[at + q.len()..].chars().next().is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'));
        if before_ok && after_ok {
            return true;
        }
        from = at + base[at..].chars().next().map_or(1, char::len_utf8);
    }
    false
}

/// Picks the GGUF model to load from `names` (the repository's files, or the files in a local directory): the one named
/// exactly `file` (a split model: any of its parts), or the one whose name carries the label `quant`, or the only one there
/// is.
///
/// Returns the name of the first part and the names of all parts, in order. Errors with the list of the available files
/// when nothing or more than one model fits.
pub fn select_gguf(names: &[String], file: Option<&str>, quant: Option<&str>) -> std::result::Result<(String, Vec<String>), GgufSelectionError> {
    let models = gguf_models(names);
    if models.is_empty() {
        return Err(GgufSelectionError(format!("no .gguf model file found (searched {} files)", names.len())));
    }
    let blank = |s: Option<&str>| s.is_none_or(|s| s.trim().is_empty());
    let what;
    let hits: Vec<(&String, &Vec<String>)> = if !blank(file) {
        let f = file.unwrap();
        what = format!("model.gguf-file={f}");
        models.iter().filter(|(_, v)| v.iter().any(|x| x == f)).collect()
    } else if !blank(quant) {
        let q = quant.unwrap();
        what = format!("model.gguf-quant={q}");
        models.iter().filter(|(k, _)| matches_quant(k, q)).collect()
    } else {
        what = "no model.gguf-file / model.gguf-quant".to_string();
        models.iter().collect()
    };
    if hits.len() == 1 {
        return Ok((hits[0].0.clone(), hits[0].1.clone()));
    }
    let mut sb = format!("{} {what}; available:", if hits.is_empty() { "no GGUF file matches" } else { "more than one GGUF file matches" });
    let shown: Vec<(&String, &Vec<String>)> = if hits.is_empty() { models.iter().collect() } else { hits };
    for (k, v) in shown {
        sb += &format!("\n  {k}");
        if v.len() > 1 {
            sb += &format!(" ({} parts)", v.len());
        }
    }
    sb += "\nset model.gguf-file to an exact file name (--gguf-file) or model.gguf-quant to a quantization label such as Q4_K_M (--gguf-quant)";
    Err(GgufSelectionError(sb))
}

/// The GGUF model files under `dir` (two levels deep), as names relative to it, sorted.
pub fn local_gguf_names(dir: &Path) -> Result<Vec<String>> {
    let mut out = Vec::new();
    if !dir.is_dir() {
        return Ok(out);
    }
    fn walk(base: &Path, d: &Path, depth: usize, out: &mut Vec<String>) -> std::io::Result<()> {
        for e in fs::read_dir(d)? {
            let e = e?;
            let p = e.path();
            if p.is_dir() {
                if depth < 2 {
                    walk(base, &p, depth + 1, out)?;
                }
            } else if p.is_file() {
                out.push(p.strip_prefix(base).unwrap_or(&p).to_string_lossy().replace('\\', "/"));
            }
        }
        Ok(())
    }
    walk(dir, dir, 1, &mut out)?;
    out.retain(|n| is_gguf_model_file(n));
    out.sort();
    Ok(out)
}

// ------------------------------------------------------------------ the hub

/// Where requests go through: the proxy of the environment (default) or never.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProxyMode {
    /// `ALL_PROXY` / `HTTPS_PROXY` / `HTTP_PROXY` and `NO_PROXY`, except for loopback hosts.
    Env,
    /// Direct connections only.
    None,
}

struct Response {
    status: u16,
    headers: HashMap<String, String>,
    body: ureq::Body,
}

/// A running download's progress line on stderr.
struct Progress {
    name: String,
    total: i64,
    start: u64,
    t0: Instant,
    last: Option<Instant>,
    quiet: bool,
}

impl Progress {
    fn update(&mut self, have: u64) {
        if self.quiet || self.last.is_some_and(|l| l.elapsed() < Duration::from_millis(250)) {
            return;
        }
        self.last = Some(Instant::now());
        self.print(have);
    }

    fn done(&self, have: u64) {
        if !self.quiet {
            self.print(have);
            eprintln!();
        }
    }

    fn print(&self, have: u64) {
        let secs = self.t0.elapsed().as_secs_f64().max(1e-3);
        let mbps = (have - self.start) as f64 / 1e6 / secs;
        if self.total > 0 {
            eprint!("\r  {:<32} {:8.1} / {:.1} MB  {:5.1}%  {:6.1} MB/s", self.name, have as f64 / 1e6, self.total as f64 / 1e6, 100.0 * have as f64 / self.total as f64, mbps);
        } else {
            eprint!("\r  {:<32} {:8.1} MB  {:6.1} MB/s", self.name, have as f64 / 1e6, mbps);
        }
    }
}

pub struct HuggingFaceHub {
    endpoint: String,
    token: Option<String>,
    /// False when a token is configured but the endpoint is plain http to a non-loopback host, so it is never sent.
    token_usable: bool,
    timeout_millis: u64,
    /// Back-off unit between attempts (`1000 * attempt` ms in Java).
    backoff_millis: u64,
    proxy: ProxyMode,
    quiet: bool,
    tls: TlsConfig,
    listings: Mutex<HashMap<String, Arc<Vec<RepoFile>>>>,
    commits: Mutex<HashMap<String, String>>,
}

impl HuggingFaceHub {
    /// The default hub: `$HF_ENDPOINT` or https://huggingface.co, token from `$HF_TOKEN`.
    pub fn new() -> Result<HuggingFaceHub> {
        HuggingFaceHub::with(None, None, DEFAULT_TIMEOUT_MILLIS)
    }

    /// `endpoint`: Hub base URL, or `None` for `$HF_ENDPOINT` / https://huggingface.co; `token`: access token, or `None` for
    /// `$HF_TOKEN` / `~/.cache/huggingface/token`; `timeout_millis`: response timeout of each request and maximum time
    /// without progress on a download.
    pub fn with(endpoint: Option<&str>, token: Option<&str>, timeout_millis: u64) -> Result<HuggingFaceHub> {
        let env_ep = std::env::var("HF_ENDPOINT").ok();
        let ep = endpoint.map(str::to_string).or(env_ep);
        let ep = match ep {
            Some(e) if !e.trim().is_empty() => e.trim_end_matches('/').to_string(),
            _ => "https://huggingface.co".to_string(),
        };
        let url = parse_url(&ep).ok_or_else(|| Error::invalid(format!("invalid Hub endpoint '{ep}'")))?;
        let token = match token {
            Some(t) if !t.trim().is_empty() => Some(t.trim().to_string()),
            _ => find_token(),
        };
        let token_usable = url.scheme == "https" || is_loopback(Some(&url.host));
        let mut hub = HuggingFaceHub {
            endpoint: ep,
            token,
            token_usable,
            timeout_millis: DEFAULT_TIMEOUT_MILLIS,
            backoff_millis: 1000,
            proxy: ProxyMode::Env,
            quiet: false,
            tls: tls_config(),
            listings: Mutex::new(HashMap::new()),
            commits: Mutex::new(HashMap::new()),
        };
        hub.set_timeout_millis(timeout_millis)?;
        Ok(hub)
    }

    /// Sets the response timeout of each request and the maximum time without progress on a download body.
    pub fn set_timeout_millis(&mut self, millis: u64) -> Result<()> {
        if millis == 0 {
            return Err(Error::invalid("timeout must be positive: 0"));
        }
        self.timeout_millis = millis;
        Ok(())
    }

    pub fn timeout_millis(&self) -> u64 {
        self.timeout_millis
    }

    /// The pause unit between attempts: attempt `n` waits `n * unit` (1000 ms in Java), or the server's `Retry-After`.
    pub fn set_backoff_millis(&mut self, unit: u64) {
        self.backoff_millis = unit;
    }

    pub fn set_proxy_mode(&mut self, mode: ProxyMode) {
        self.proxy = mode;
    }

    /// No progress output on stderr.
    pub fn set_quiet(&mut self, quiet: bool) {
        self.quiet = quiet;
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// True if the configured token is ever sent (https, or a loopback mirror).
    pub fn token_usable(&self) -> bool {
        self.token.is_some() && self.token_usable
    }

    /// The hint appended to a 401 / 403: what to do about the token.
    fn auth_hint(&self, status: u16) -> String {
        if status != 401 && status != 403 {
            return String::new();
        }
        match &self.token {
            None => " (gated/private repo? set HF_TOKEN)".to_string(),
            Some(_) if self.token_usable => " (is HF_TOKEN valid and allowed to read this repo?)".to_string(),
            Some(_) => format!(" (token withheld: endpoint {} is not https)", self.endpoint),
        }
    }

    fn agent(&self, streaming: bool) -> ureq::Agent {
        let timeout = Duration::from_millis(self.timeout_millis);
        let mut b = ureq::Agent::config_builder()
            .max_redirects(0)
            .max_redirects_will_error(false)
            .http_status_as_error(false)
            .tls_config(self.tls.clone())
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_recv_response(Some(timeout))
            .proxy(None);
        if !streaming {
            // a whole API call, body included
            b = b.timeout_global(Some(timeout));
        }
        ureq::Agent::new_with_config(b.build())
    }

    fn proxied_agent(&self, streaming: bool, host: &str) -> ureq::Agent {
        if self.proxy == ProxyMode::None || is_loopback(Some(host)) {
            return self.agent(streaming);
        }
        let timeout = Duration::from_millis(self.timeout_millis);
        let mut b = ureq::Agent::config_builder()
            .max_redirects(0)
            .max_redirects_will_error(false)
            .http_status_as_error(false)
            .tls_config(self.tls.clone())
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_recv_response(Some(timeout))
            .proxy(ureq::Proxy::try_from_env());
        if !streaming {
            b = b.timeout_global(Some(timeout));
        }
        ureq::Agent::new_with_config(b.build())
    }

    /// Sends a GET, following redirects manually; the auth header is only sent to the Hub endpoint itself, and only over
    /// https (or to a loopback mirror) so the token never travels in clear text.
    fn send(&self, uri: &str, range: Option<&str>, streaming: bool) -> std::result::Result<Response, Fail> {
        let hub_host = parse_url(&self.endpoint).map(|u| u.host);
        let mut current = uri.to_string();
        for _ in 0..=MAX_REDIRECTS {
            let u = parse_url(&current).ok_or_else(|| Fail::Io(format!("invalid URL {current}")))?;
            let agent = self.proxied_agent(streaming, &u.host);
            let mut req = agent.get(&current).header("User-Agent", "jllm-serve/1.0 (rust)");
            if let Some(t) = &self.token
                && self.token_usable
                && hub_host.as_deref() == Some(u.host.as_str())
                && (u.scheme == "https" || is_loopback(Some(&u.host)))
            {
                req = req.header("Authorization", format!("Bearer {t}"));
            }
            if let Some(r) = range {
                req = req.header("Range", r);
            }
            let resp = req.call().map_err(|e| Fail::Io(describe_ureq(&e, &current, self.timeout_millis)))?;
            let status = resp.status().as_u16();
            let headers: HashMap<String, String> = resp.headers().iter().filter_map(|(k, v)| v.to_str().ok().map(|v| (k.as_str().to_ascii_lowercase(), v.to_string()))).collect();
            if matches!(status, 301 | 302 | 303 | 307 | 308) {
                let loc = headers.get("location").ok_or_else(|| Fail::Io(format!("redirect without Location from {uri}")))?;
                current = resolve_location(&current, loc).ok_or_else(|| Fail::Io(format!("invalid redirect to {loc}")))?;
                continue;
            }
            return Ok(Response { status, headers, body: resp.into_body() });
        }
        Err(Fail::Io(format!("too many redirects for {uri}")))
    }

    fn status_error(&self, status: u16, headers: &HashMap<String, String>, message: String) -> Fail {
        let retry_after = headers.get("retry-after").and_then(|h| h.trim().parse::<u64>().ok()).map_or(0, |s| s.min(300) * 1000); // seconds; an HTTP date is ignored
        Fail::Status(HttpStatusError { status, retry_after_millis: retry_after, message })
    }

    // -------------------------------------------------------------- listing

    /// The commit `revision` of `repo` resolves to (the listing's `sha`), or `None` if the Hub did not report one.
    pub fn commit_sha(&self, repo: &str, revision: &str) -> Result<Option<String>> {
        self.list_files(repo, revision)?;
        Ok(self.commits.lock().unwrap().get(&format!("{repo}@{revision}")).cloned())
    }

    /// The listing [`HuggingFaceHub::list_files`] already fetched for `repo` at `revision` (no request is made).
    pub fn cached_listing(&self, repo: &str, revision: &str) -> Option<Arc<Vec<RepoFile>>> {
        self.listings.lock().unwrap().get(&format!("{repo}@{revision}")).cloned()
    }

    /// Lists the files of `repo` at `revision` (cached per repo / revision).
    pub fn list_files(&self, repo: &str, revision: &str) -> Result<Arc<Vec<RepoFile>>> {
        let key = format!("{repo}@{revision}");
        if let Some(c) = self.cached_listing(repo, revision) {
            return Ok(c);
        }
        let uri = format!("{}/api/models/{repo}/revision/{}?blobs=true", self.endpoint, encode_segment(revision));
        let mut attempt = 1;
        let body = loop {
            match self.get_text(&uri) {
                Ok(b) => break b,
                Err(f) => {
                    if attempt >= MAX_ATTEMPTS || !f.retryable() {
                        return Err(f.into());
                    }
                    eprintln!("  listing {repo}: {}, retrying ({attempt}/{MAX_ATTEMPTS})", f.message());
                    std::thread::sleep(Duration::from_millis(f.backoff_millis(attempt, self.backoff_millis)));
                    attempt += 1;
                }
            }
        };
        let info = json::parse(&body).ok().filter(|v| matches!(v, Value::Object(_)));
        let Some(info) = info else {
            let why = json::parse(&body).err().map_or_else(|| "expected a JSON object".to_string(), |e| e.to_string());
            return Err(io_err(format!("Hub API {uri} returned invalid JSON: {why}")));
        };
        let Some(siblings) = info.list("siblings") else { return Err(io_err("Hub API response has no 'siblings'")) };
        let mut files = Vec::new();
        for o in siblings {
            let Some(name) = o.get("rfilename").and_then(Value::as_str) else { continue };
            let lfs = o.get("lfs").filter(|v| matches!(v, Value::Object(_)));
            let size = match lfs {
                Some(l) => l.num("size", -1),
                None => o.num("size", -1),
            };
            let sha = lfs.and_then(|l| l.get("sha256")).and_then(Value::as_str);
            files.push(RepoFile::new(name, size, sha));
        }
        let files = Arc::new(files);
        self.listings.lock().unwrap().insert(key.clone(), files.clone());
        if let Some(c) = info.get("sha").and_then(Value::as_str)
            && !c.trim().is_empty()
        {
            self.commits.lock().unwrap().insert(key, c.to_string());
        }
        Ok(files)
    }

    fn get_text(&self, uri: &str) -> std::result::Result<String, Fail> {
        let mut resp = self.send(uri, None, false)?;
        let body = resp.body.with_config().limit(256 << 20).read_to_string().map_err(|e| Fail::Io(describe_ureq(&e, uri, self.timeout_millis)))?;
        if resp.status != 200 {
            let msg = format!("Hub API {uri} returned HTTP {}{}: {}", resp.status, self.auth_hint(resp.status), truncate(&body));
            return Err(self.status_error(resp.status, &resp.headers, msg));
        }
        Ok(body)
    }

    // -------------------------------------------------------------- downloads

    /// Downloads the inference files of `repo` into `dir`, skipping files that are already complete: the metadata files
    /// first, then exactly the weight shards [`weight_file_names`] derives from them. The free-space check covers that same
    /// set of shards.
    pub fn download(&self, repo: &str, revision: &str, dir: &Path) -> Result<PathBuf> {
        self.download_metadata(repo, revision, dir)?;
        let by_name: HashMap<String, RepoFile> = self.list_files(repo, revision)?.iter().map(|f| (f.name.clone(), f.clone())).collect();
        let mut weights = Vec::new();
        let mut total = 0u64;
        for name in weight_file_names(dir)? {
            let Some(f) = by_name.get(&name) else {
                let extra = if dir.join("model.safetensors.index.json").is_file() {
                    " although model.safetensors.index.json lists it".to_string()
                } else {
                    " (and no model.safetensors.index.json): only safetensors checkpoints are supported".to_string()
                };
                return Err(io_err(format!("{repo} has no {name}{extra}")));
            };
            let t = dir.join(&name);
            if !(t.is_file() && fs::metadata(&t)?.len() as i64 == f.size) {
                total += f.size.max(0) as u64;
            }
            weights.push(f.clone());
        }
        if let Ok(free) = fs4::available_space(dir)
            && total > free
        {
            return Err(io_err(format!(
                "need {} GB for {repo} but only {} GB are free; use 'run/serve ... --low-disk' to download, quantize and delete shards one at a time",
                gb(total),
                gb(free)
            )));
        }
        eprintln!("Downloading {repo}@{revision} ({} shards, {:.1} MB) into {}", weights.len(), total as f64 / 1e6, dir.display());
        for f in &weights {
            self.download_file(repo, revision, f, dir)?;
        }
        Ok(dir.to_path_buf())
    }

    /// Downloads the small config / tokenizer / index files only (shards are fetched on demand by
    /// [`HuggingFaceHub::ensure`]).
    pub fn download_metadata(&self, repo: &str, revision: &str, dir: &Path) -> Result<PathBuf> {
        fs::create_dir_all(dir)?;
        for f in self.list_files(repo, revision)?.iter() {
            if is_metadata_file(&f.name) {
                self.download_file(repo, revision, f, dir)?;
            }
        }
        Ok(dir.to_path_buf())
    }

    /// Makes sure one file of the repo is present in `dir` and returns its path.
    pub fn ensure(&self, repo: &str, revision: &str, dir: &Path, name: &str) -> Result<PathBuf> {
        let listing = self.list_files(repo, revision)?;
        let f = listing.iter().find(|x| x.name == name).ok_or_else(|| io_err(format!("{name} is not in {repo}")))?;
        self.download_file(repo, revision, f, dir)?;
        Ok(dir.join(name))
    }

    /// Downloads the GGUF model chosen by `file` / `quant` (see [`select_gguf`]) into `dir`: only that file and its split
    /// siblings, each resumable and SHA-256 verified like every other download. Returns the path of the first (or only) file.
    pub fn download_gguf(&self, repo: &str, revision: &str, dir: &Path, file: Option<&str>, quant: Option<&str>) -> Result<PathBuf> {
        let listing = self.list_files(repo, revision)?;
        let by_name: HashMap<&str, &RepoFile> = listing.iter().map(|f| (f.name.as_str(), f)).collect();
        let names: Vec<String> = listing.iter().map(|f| f.name.clone()).collect();
        let (first, parts) = select_gguf(&names, file, quant).map_err(|e| GgufSelectionError(format!("{repo}: {}", e.0)))?;
        fs::create_dir_all(dir)?;
        let mut need = 0u64;
        for n in &parts {
            let t = dir.join(n);
            let f = by_name[n.as_str()];
            if !(t.is_file() && fs::metadata(&t)?.len() as i64 == f.size) {
                need += f.size.max(0) as u64;
            }
        }
        if let Ok(free) = fs4::available_space(dir)
            && need > free
        {
            return Err(io_err(format!("need {} GB for {first} but only {} GB are free", gb(need), gb(free))));
        }
        eprintln!("Downloading {repo}@{revision}: {first} ({} file{}, {:.1} MB) into {}", parts.len(), if parts.len() == 1 { "" } else { "s" }, need as f64 / 1e6, dir.display());
        for n in &parts {
            self.download_file(repo, revision, by_name[n.as_str()], dir)?;
        }
        Ok(dir.join(first))
    }

    /// Re-hashes `part` from disk and returns its length.
    fn resume_state(part: &Path, size: i64, sha: &mut Sha256) -> Result<u64> {
        let mut have = if part.is_file() { fs::metadata(part)?.len() } else { 0 };
        if size >= 0 && have > size as u64 {
            have = 0;
        }
        if have > 0 {
            hash_existing(part, have, sha)?;
        }
        Ok(have)
    }

    /// Downloads one file of the repository into `dir` (resumable, verified), unless it is already complete there.
    pub fn download_file(&self, repo: &str, revision: &str, f: &RepoFile, dir: &Path) -> Result<()> {
        let target = normalize(&dir.join(&f.name));
        if !target.starts_with(normalize(dir)) {
            return Err(io_err(format!("refusing to write outside model dir: {}", f.name)));
        }
        if target.is_file() && (f.size < 0 || fs::metadata(&target)?.len() as i64 == f.size) {
            if !self.quiet {
                eprintln!("  {:<32} up to date", f.name);
            }
            return Ok(());
        }
        if let Some(p) = target.parent() {
            fs::create_dir_all(p)?;
        }
        let part = {
            let mut n = target.file_name().unwrap_or_default().to_os_string();
            n.push(".incomplete");
            target.with_file_name(n)
        };
        let uri = format!("{}/{repo}/resolve/{}/{}", self.endpoint, encode_segment(revision), encode_path(&f.name));

        // A checksum mismatch means the partial file on disk was corrupt (or the file changed on the Hub while we were
        // resuming), so the download is restarted once from byte 0 before giving up.
        for pass in 1.. {
            let mut sha = Sha256::new();
            let mut have = Self::resume_state(&part, f.size, &mut sha)?;
            let mut attempt = 1;
            loop {
                match self.transfer(&uri, &part, have, f, &mut sha) {
                    Ok(n) => {
                        have = n;
                        break;
                    }
                    Err(fail) => {
                        if attempt >= MAX_ATTEMPTS || !fail.retryable() {
                            return Err(fail.into());
                        }
                        eprintln!("\n  {}: {}, retrying ({attempt}/{MAX_ATTEMPTS})", f.name, fail.message());
                        std::thread::sleep(Duration::from_millis(fail.backoff_millis(attempt, self.backoff_millis)));
                        attempt += 1;
                        // resume from what is on disk; re-hash it since the stream state is unknown
                        sha = Sha256::new();
                        have = Self::resume_state(&part, -1, &mut sha)?;
                    }
                }
            }
            if f.size >= 0 && have as i64 != f.size {
                return Err(io_err(format!("{}: size mismatch, got {have} expected {}", f.name, f.size)));
            }
            if let Some(want) = &f.sha256 {
                let got = hex(&sha.finalize());
                if !got.eq_ignore_ascii_case(want) {
                    let _ = fs::remove_file(&part);
                    if pass == 1 {
                        eprintln!("  {}: sha256 mismatch (got {got}), downloading again from the start", f.name);
                        continue;
                    }
                    return Err(io_err(format!("{}: sha256 mismatch, got {got} expected {want}", f.name)));
                }
            }
            fs::rename(&part, &target)?;
            return Ok(());
        }
        unreachable!("the pass loop returns")
    }

    /// Streams `uri` into `part` starting at byte `have`; returns the final size.
    fn transfer(&self, uri: &str, part: &Path, have: u64, f: &RepoFile, sha: &mut Sha256) -> std::result::Result<u64, Fail> {
        let mut have = have;
        let range = if have > 0 { Some(format!("bytes={have}-")) } else { None };
        let resp = self.send(uri, range.as_deref(), true)?;
        let status = resp.status;
        if status == 416 && have > 0 && (f.size < 0 || have as i64 == f.size) {
            // Range Not Satisfiable at the end of the file: the download is complete. With an unknown size (no LFS entry)
            // the 416 itself is the only evidence; the sha256 check does not apply there.
            return Ok(have);
        }
        let append;
        if status == 206 {
            append = true;
        } else if status == 200 {
            append = false;
            if have > 0 {
                *sha = Sha256::new();
            }
            have = 0;
        } else {
            let mut body = resp.body;
            let mut text = String::new();
            let _ = body.as_reader().take(512).read_to_string(&mut text);
            let msg = format!("GET {uri} returned HTTP {status}{}: {}", self.auth_hint(status), truncate(&text));
            return Err(self.status_error(status, &resp.headers, msg));
        }
        let size = if f.size >= 0 { f.size } else { have as i64 + resp.headers.get("content-length").and_then(|v| v.trim().parse::<i64>().ok()).unwrap_or(-1) };
        let mut progress = Progress { name: f.name.clone(), total: size, start: have, t0: Instant::now(), last: None, quiet: self.quiet };
        let mut out = if append { OpenOptions::new().create(true).append(true).open(part)? } else { OpenOptions::new().create(true).write(true).truncate(true).open(part)? };
        let timeout = Duration::from_millis(self.timeout_millis);
        // the reader thread is the stall watchdog's other half: this thread waits for a chunk at most `timeout`
        let (tx, rx) = sync_channel::<std::io::Result<Vec<u8>>>(4);
        let mut body = resp.body;
        std::thread::spawn(move || {
            let mut reader = body.as_reader();
            let mut buf = vec![0u8; 256 << 10];
            loop {
                match reader.read(&mut buf) {
                    Ok(0) => return,
                    Ok(n) => {
                        if tx.send(Ok(buf[..n].to_vec())).is_err() {
                            return;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        return;
                    }
                }
            }
        });
        loop {
            match rx.recv_timeout(timeout) {
                Ok(Ok(chunk)) => {
                    out.write_all(&chunk)?;
                    sha.update(&chunk);
                    have += chunk.len() as u64;
                    progress.update(have);
                }
                Ok(Err(e)) => {
                    out.flush()?;
                    return Err(Fail::Io(e.to_string()));
                }
                Err(RecvTimeoutError::Timeout) => {
                    out.flush()?;
                    return Err(Fail::Io(format!("no data received for {}", describe(self.timeout_millis))));
                }
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        out.flush()?;
        progress.done(have);
        Ok(have)
    }
}

fn describe_ureq(e: &ureq::Error, uri: &str, timeout_millis: u64) -> String {
    match e {
        ureq::Error::Timeout(_) => format!("no response from {uri} within {}", describe(timeout_millis)),
        other => format!("{other} ({uri})"),
    }
}

/// Lexical normalization (`Path.normalize`): `.` and `x/..` segments removed, without touching the file system.
fn normalize(p: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push("..");
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Feeds the first `len` bytes of `p` into `sha`.
fn hash_existing(p: &Path, len: u64, sha: &mut Sha256) -> Result<()> {
    let mut f = File::open(p)?.take(len);
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            return Ok(());
        }
        sha.update(&buf[..n]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn urls_and_locations() {
        let u = parse_url("https://User:pw@Example.COM:8443/a/b?c=d").unwrap();
        assert_eq!((u.scheme.as_str(), u.host.as_str(), u.authority.as_str(), u.rest.as_str()), ("https", "example.com", "Example.COM:8443", "/a/b?c=d"));
        assert_eq!(parse_url("http://[::1]:80/x").unwrap().host, "[::1]");
        assert!(parse_url("nope").is_none());
        let base = "https://hub.example/org/m/resolve/main/f.bin?x=1";
        assert_eq!(resolve_location(base, "https://cdn.example/blob").unwrap(), "https://cdn.example/blob");
        assert_eq!(resolve_location(base, "//cdn.example/blob").unwrap(), "https://cdn.example/blob");
        assert_eq!(resolve_location(base, "/api/x").unwrap(), "https://hub.example/api/x");
        assert_eq!(resolve_location(base, "g.bin?y=2").unwrap(), "https://hub.example/org/m/resolve/main/g.bin?y=2");
        assert!(is_loopback(Some("localhost")) && is_loopback(Some("127.0.0.5")) && is_loopback(Some("[::1]")) && is_loopback(Some("0:0:0:0:0:0:0:1")));
        assert!(!is_loopback(Some("example.com")) && !is_loopback(None) && !is_loopback(Some("10.0.0.1")));
    }

    #[test]
    fn encoding_is_javas_url_encoder() {
        assert_eq!(encode_segment("refs/pr/1"), "refs%2Fpr%2F1");
        assert_eq!(encode_segment("a b+c~d*e.f-g_h"), "a%20b%2Bc%7Ed*e.f-g_h");
        assert_eq!(encode_segment("é"), "%C3%A9");
        assert_eq!(encode_path("sub dir/Qwen3 0.6B.gguf"), "sub%20dir/Qwen3%200.6B.gguf");
    }

    #[test]
    fn gb_rounds_half_up() {
        assert_eq!(gb(1_250_000_000), "1.3");
        assert_eq!(gb(0), "0.0");
        assert_eq!(gb(60_000_000_000), "60.0");
    }

    #[test]
    fn metadata_and_gguf_file_classes() {
        assert!(is_metadata_file("config.json") && is_metadata_file("model.safetensors.index.json") && !is_metadata_file("model.safetensors"));
        assert!(is_gguf_model_file("a/b/X.GGUF") && !is_gguf_model_file("mmproj-F16.gguf") && !is_gguf_model_file("sub/MMPROJ-x.gguf") && !is_gguf_model_file("x.bin"));
    }

    // ---- GgufHubTest

    const UNSLOTH: &[&str] = &[
        ".gitattributes",
        "README.md",
        "config.json",
        "Qwen3-0.6B-BF16.gguf",
        "Qwen3-0.6B-IQ4_XS.gguf",
        "Qwen3-0.6B-Q2_K.gguf",
        "Qwen3-0.6B-Q4_0.gguf",
        "Qwen3-0.6B-Q4_1.gguf",
        "Qwen3-0.6B-Q4_K_M.gguf",
        "Qwen3-0.6B-Q4_K_S.gguf",
        "Qwen3-0.6B-Q8_0.gguf",
        "Qwen3-0.6B-UD-Q4_K_XL.gguf",
        "Qwen3-0.6B-UD-Q8_K_XL.gguf",
        "mmproj-F16.gguf",
        "imatrix_unsloth.dat",
    ];

    fn select(n: &[&str], file: Option<&str>, quant: Option<&str>) -> String {
        match select_gguf(&names(n), file, quant) {
            Ok((first, _)) => first,
            Err(e) => format!("ERROR {e}"),
        }
    }

    #[test]
    fn gguf_selection_by_quant_and_file() {
        assert_eq!(select(UNSLOTH, None, Some("Q4_K_M")), "Qwen3-0.6B-Q4_K_M.gguf");
        assert_eq!(select(UNSLOTH, None, Some("q4_k_m")), "Qwen3-0.6B-Q4_K_M.gguf", "case insensitive");
        assert_eq!(select(UNSLOTH, None, Some("Q8_0")), "Qwen3-0.6B-Q8_0.gguf", "Q8_0 is not Q8_K_XL");
        assert_eq!(select(UNSLOTH, None, Some("Q4_0")), "Qwen3-0.6B-Q4_0.gguf");
        assert_eq!(select(UNSLOTH, None, Some("Q4_K_XL")), "Qwen3-0.6B-UD-Q4_K_XL.gguf");
        let r = select(UNSLOTH, None, Some("Q4_K"));
        assert!(r.starts_with("ERROR no GGUF file matches model.gguf-quant=Q4_K") && r.contains("Qwen3-0.6B-Q4_K_M.gguf") && r.contains("Qwen3-0.6B-Q8_0.gguf") && !r.contains("mmproj"), "Q4_K is a prefix of other labels: {r}");
        assert!(select(UNSLOTH, None, Some("Q4")).starts_with("ERROR no GGUF"), "Q4 alone matches nothing");
        assert_eq!(select(UNSLOTH, Some("Qwen3-0.6B-Q4_1.gguf"), None), "Qwen3-0.6B-Q4_1.gguf");
        assert_eq!(select(UNSLOTH, Some("Qwen3-0.6B-Q4_1.gguf"), Some("Q8_0")), "Qwen3-0.6B-Q4_1.gguf", "the exact file wins over the label");
        assert!(select(UNSLOTH, Some("Qwen3-0.6B-Q9.gguf"), None).contains("no GGUF file matches model.gguf-file"));
        let r = select(UNSLOTH, None, None);
        assert!(r.starts_with("ERROR more than one GGUF file matches") && r.contains("Q2_K") && r.contains("--gguf-quant"), "{}", &r[..80.min(r.len())]);
        assert_eq!(select(&["model-Q4_K_M.gguf", "README.md"], None, None), "model-Q4_K_M.gguf", "a single file needs no selection");
        assert_eq!(select(&["a/b/model-Q4_K_M.gguf", "a/b/model-Q8_0.gguf"], None, Some("Q8_0")), "a/b/model-Q8_0.gguf", "files in a subdirectory");
        assert!(select(&["README.md"], None, None).starts_with("ERROR no .gguf model file"));
        assert_eq!(select(UNSLOTH, Some("  "), Some("Q8_0")), "Qwen3-0.6B-Q8_0.gguf", "a blank file name is no selection");
    }

    #[test]
    fn a_split_model_is_one_choice() {
        let split = ["M-Q4_K_M-00001-of-00003.gguf", "M-Q4_K_M-00002-of-00003.gguf", "M-Q4_K_M-00003-of-00003.gguf", "M-Q8_0.gguf"];
        let (first, parts) = select_gguf(&names(&split), None, Some("Q4_K_M")).unwrap();
        assert_eq!((first.as_str(), parts.len()), ("M-Q4_K_M-00001-of-00003.gguf", 3));
        let (first, parts) = select_gguf(&names(&split), Some("M-Q4_K_M-00002-of-00003.gguf"), None).unwrap();
        assert_eq!((first.as_str(), parts.len()), ("M-Q4_K_M-00001-of-00003.gguf", 3), "naming any part selects all parts");
        let e = select_gguf(&names(&split), None, None).unwrap_err().0;
        assert!(e.contains("M-Q4_K_M-00001-of-00003.gguf (3 parts)"), "{e}");
    }

    #[test]
    fn gguf_repos() {
        assert!(is_gguf_repo(&[RepoFile::new("a.gguf", 1, None)]));
        assert!(!is_gguf_repo(&[RepoFile::new("a.gguf", 1, None), RepoFile::new("model.safetensors", 1, None)]), "a repo with safetensors is not a GGUF one");
        assert!(!is_gguf_repo(&[RepoFile::new("mmproj-x.gguf", 1, None)]), "mmproj alone is not a model");
    }

    #[test]
    fn local_names_two_levels_deep() {
        let d = tempfile::tempdir().unwrap();
        fs::create_dir_all(d.path().join("a/b/c")).unwrap();
        for f in ["m.gguf", "a/n.gguf", "a/b/o.gguf", "a/b/c/deep.gguf", "mmproj-x.gguf", "x.bin", "p.gguf.incomplete"] {
            fs::write(d.path().join(f), b"x").unwrap();
        }
        assert_eq!(local_gguf_names(d.path()).unwrap(), ["a/n.gguf", "m.gguf"], "the Java walk is two levels: files at depth 2 of the walk root");
        assert!(local_gguf_names(&d.path().join("missing")).unwrap().is_empty());
    }

    #[test]
    fn quant_labels_are_whole_words() {
        assert!(matches_quant("dir/Model-Q4_K_M.gguf", "q4_k_m"));
        assert!(!matches_quant("Model-Q4_K_M.gguf", "Q4_K"));
        assert!(!matches_quant("Model-Q8_K_XL.gguf", "Q8_0"));
        assert!(matches_quant("model.Q8_0.gguf", "Q8_0"));
        assert!(!matches_quant("modelQ8_0.gguf", "Q8_0"), "a letter before the label");
    }

    #[test]
    fn weight_files_come_from_the_index() {
        let d = tempfile::tempdir().unwrap();
        assert_eq!(weight_file_names(d.path()).unwrap(), ["model.safetensors"]);
        fs::write(d.path().join("model.safetensors.index.json"), r#"{"weight_map":{"a":"model-2.safetensors","b":"model-1.safetensors","c":"model-2.safetensors"}}"#).unwrap();
        assert_eq!(weight_file_names(d.path()).unwrap(), ["model-1.safetensors", "model-2.safetensors"]);
        fs::write(d.path().join("model.safetensors.index.json"), r#"{"weight_map":{"a":"../x.safetensors"}}"#).unwrap();
        assert!(weight_file_names(d.path()).is_err(), "a hostile shard name is refused");
    }

    #[test]
    fn the_token_is_withheld_from_plain_http() {
        let h = HuggingFaceHub::with(Some("http://example.invalid/"), Some("tok"), 1000).unwrap();
        assert_eq!(h.endpoint(), "http://example.invalid");
        assert!(!h.token_usable());
        assert_eq!(h.auth_hint(401), " (token withheld: endpoint http://example.invalid is not https)");
        assert_eq!(h.auth_hint(200), "");
        assert!(HuggingFaceHub::with(Some("http://127.0.0.1:1"), Some("tok"), 1000).unwrap().token_usable());
        assert!(HuggingFaceHub::with(Some("https://hub.example"), Some("tok"), 1000).unwrap().token_usable());
        assert_eq!(HuggingFaceHub::with(Some("https://hub.example"), Some("tok"), 1000).unwrap().auth_hint(403), " (is HF_TOKEN valid and allowed to read this repo?)");
        assert!(HuggingFaceHub::with(Some("https://h"), Some("t"), 0).is_err());
    }

    #[test]
    fn a_ca_bundle_is_parsed() {
        if let Some(p) = ca_bundle_path() {
            assert!(!load_ca_bundle(&p).unwrap().is_empty(), "{}", p.display());
        }
        let d = tempfile::tempdir().unwrap();
        fs::write(d.path().join("empty.pem"), "nothing here").unwrap();
        assert!(load_ca_bundle(&d.path().join("empty.pem")).is_err());
    }
}
