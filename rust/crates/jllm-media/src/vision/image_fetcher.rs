//! Port of `vision/ImageFetcher.java`: downloads the picture a request names by URL, with the rules the console's
//! `fetch_url` tool has: only `http` and `https`, every redirect hop checked again, loopback / private / link-local /
//! multicast addresses refused unless allowed, a size limit that stops the download rather than checking afterwards.
//!
//! HTTP is `ureq` 3 with rustls. The agent honours the environment as a command line tool would: `HTTPS_PROXY` /
//! `HTTP_PROXY` / `ALL_PROXY` (and lower-case) with `NO_PROXY`, and the CA file named by `SSL_CERT_FILE`, or, when
//! that is not set, the sandbox's `/root/.ccr/ca-bundle.crt` if it exists (a TLS-intercepting proxy signs with its
//! own CA). Without either the built-in Mozilla roots are used. Loopback hosts never go through a proxy.
//!
//! Same as Java, the address check resolves the host name and the HTTP client resolves it again afterwards, so a
//! DNS answer that changes in between is not caught; when a proxy is used the proxy does the final resolution.

use std::io::Read;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, ToSocketAddrs};
use std::sync::Arc;
use std::time::Duration;

/// Why a fetch failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FetchError {
    /// Java `IOException`: network, HTTP status, size limits, a malformed URL.
    Io(String),
    /// Java `IllegalArgumentException`: a scheme, host or address the rules refuse.
    Refused(String),
}

impl std::fmt::Display for FetchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FetchError::Io(m) | FetchError::Refused(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for FetchError {}

/// A parsed URL: the parts the fetch rules need.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Uri {
    /// Lower-cased scheme, empty when the URL has none.
    pub scheme: String,
    /// The host as `java.net.URI.getHost()` gives it: IPv6 literals keep their brackets. `None` when absent.
    pub host: Option<String>,
    /// The text after the scheme's `:` up to the path: `//authority`, or empty.
    authority_end: usize,
    raw: String,
}

impl Uri {
    /// Parses the subset of RFC 3986 the rules need.
    ///
    /// # Errors
    /// `FetchError::Io("invalid image URL: ...")` for characters a URI cannot hold.
    pub fn parse(url: &str) -> Result<Uri, FetchError> {
        let raw = url.to_string();
        for (i, c) in raw.char_indices() {
            if c.is_ascii_control() || c == ' ' || "\"<>\\^`{|}".contains(c) {
                return Err(FetchError::Io(format!("invalid image URL: Illegal character at index {i}: {raw}")));
            }
        }
        let scheme_end = raw.find(':').filter(|&i| {
            i > 0 && raw.as_bytes()[0].is_ascii_alphabetic() && raw[..i].bytes().all(|b| b.is_ascii_alphanumeric() || b"+-.".contains(&b))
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
            let host = if hostport.starts_with('[') {
                hostport.find(']').map(|i| hostport[..=i].to_string())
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
        Ok(Uri { scheme, host, authority_end, raw })
    }

    /// `URI.resolve(String)` for the cases a `Location` header has: absolute URLs, network-path (`//host/x`),
    /// absolute-path (`/x`), query-only and relative paths, with dot segments removed.
    pub fn resolve(&self, reference: &str) -> Result<Uri, FetchError> {
        let r = reference.trim();
        if Uri::parse(r).map(|u| !u.scheme.is_empty()).unwrap_or(false) {
            return Uri::parse(r);
        }
        let base_auth = &self.raw[..self.authority_end]; // scheme://authority
        if let Some(rest) = r.strip_prefix("//") {
            return Uri::parse(&format!("{}://{rest}", self.scheme));
        }
        let path_and_more = &self.raw[self.authority_end..];
        let base_path_end = path_and_more.find(['?', '#']).unwrap_or(path_and_more.len());
        let base_path = &path_and_more[..base_path_end];
        let (ref_path_q, _) = r.split_once('#').unwrap_or((r, ""));
        if ref_path_q.starts_with('/') {
            return Uri::parse(&format!("{base_auth}{}", remove_dots(ref_path_q)));
        }
        if ref_path_q.is_empty() {
            return Uri::parse(&format!("{base_auth}{base_path}"));
        }
        if ref_path_q.starts_with('?') {
            return Uri::parse(&format!("{base_auth}{base_path}{ref_path_q}"));
        }
        let dir = &base_path[..base_path.rfind('/').map_or(0, |i| i + 1)];
        let (p, q) = ref_path_q.split_once('?').map_or((ref_path_q, String::new()), |(p, q)| (p, format!("?{q}")));
        let merged = if base_path.is_empty() && self.authority_end > 0 { format!("/{p}") } else { format!("{dir}{p}") };
        Uri::parse(&format!("{base_auth}{}{q}", remove_dots(&merged)))
    }

    pub fn as_str(&self) -> &str {
        &self.raw
    }
}

fn remove_dots(path: &str) -> String {
    let mut out: Vec<&str> = Vec::new();
    let segs: Vec<&str> = path.split('/').collect();
    for (i, s) in segs.iter().enumerate() {
        match *s {
            "." => {
                if i == segs.len() - 1 {
                    out.push("");
                }
            }
            ".." => {
                if out.len() > 1 {
                    out.pop();
                }
                if i == segs.len() - 1 {
                    out.push("");
                }
            }
            s => out.push(s),
        }
    }
    out.join("/")
}

/// Downloads pictures by URL.
#[derive(Debug, Clone)]
pub struct ImageFetcher {
    allow_private: bool,
    max_bytes: i64,
}

impl ImageFetcher {
    /// `allow_private`: whether addresses on private networks and the machine itself may be fetched; `max_bytes`:
    /// largest download accepted.
    pub fn new(allow_private: bool, max_bytes: i64) -> ImageFetcher {
        ImageFetcher { allow_private, max_bytes }
    }

    /// The bytes behind an `http(s)` URL.
    pub fn fetch(&self, url: &str) -> Result<Vec<u8>, FetchError> {
        let mut uri = Uri::parse(strip(url))?;
        let mut response = None;
        for _hop in 0..6 {
            check(&uri, self.allow_private)?;
            let agent = agent_for(&uri);
            let r = agent
                .get(uri.as_str())
                .header("User-Agent", "jllm-serve")
                .header("Accept", "image/*,*/*;q=0.5")
                .call()
                .map_err(|e| FetchError::Io(e.to_string()))?;
            let sc = r.status().as_u16();
            if let (true, Some(loc)) = ((300..400).contains(&sc), r.headers().get("location").and_then(|v| v.to_str().ok())) {
                uri = uri.resolve(loc)?;
                continue;
            }
            response = Some(r);
            break;
        }
        let Some(mut r) = response else {
            return Err(FetchError::Io(format!("too many redirects fetching {url}")));
        };
        if r.status().as_u16() >= 400 {
            return Err(FetchError::Io(format!("HTTP {} from {}", r.status().as_u16(), uri.as_str())));
        }
        let declared: i64 =
            r.headers().get("content-length").and_then(|v| v.to_str().ok()).and_then(|v| v.trim().parse().ok()).unwrap_or(-1);
        if declared > self.max_bytes {
            return Err(FetchError::Io(format!("the image at {} is {declared} bytes, the limit is {}", uri.as_str(), self.max_bytes)));
        }
        let want = (self.max_bytes.max(0) as u64).saturating_add(1);
        let mut bytes = Vec::new();
        r.body_mut().as_reader().take(want).read_to_end(&mut bytes).map_err(|e| FetchError::Io(e.to_string()))?;
        if bytes.len() as i64 > self.max_bytes {
            return Err(FetchError::Io(format!("the image at {} is larger than the limit of {} bytes", uri.as_str(), self.max_bytes)));
        }
        Ok(bytes)
    }
}

/// `String.strip()` for the URL a request carries (ASCII and Unicode spaces at the ends).
fn strip(s: &str) -> &str {
    s.trim()
}

/// Only http(s), and no loopback / private / link-local hosts unless allowed.
pub fn check(uri: &Uri, allow_private: bool) -> Result<(), FetchError> {
    if uri.scheme != "http" && uri.scheme != "https" {
        return Err(FetchError::Refused("only http and https image URLs can be fetched (or a data: URL)".into()));
    }
    let Some(host) = &uri.host else {
        return Err(FetchError::Refused("the image URL has no host".into()));
    };
    if allow_private {
        return Ok(());
    }
    for a in resolve_host(host)? {
        if is_private(a) {
            return Err(FetchError::Refused(format!(
                "{host} is a private address; fetching it is turned off (vision.allow-private-urls, or the Tools tab's fetch setting in the console)"
            )));
        }
    }
    Ok(())
}

/// `InetAddress.getAllByName(host)`.
fn resolve_host(host: &str) -> Result<Vec<IpAddr>, FetchError> {
    let bare = host.strip_prefix('[').and_then(|h| h.strip_suffix(']')).unwrap_or(host);
    if let Ok(ip) = bare.parse::<IpAddr>() {
        return Ok(vec![ip]);
    }
    (bare, 0u16)
        .to_socket_addrs()
        .map(|it| it.map(|s| s.ip()).collect())
        .map_err(|_| FetchError::Io(format!("{host}: Name or service not known")))
}

/// Java's `isLoopbackAddress || isSiteLocalAddress || isLinkLocalAddress || isAnyLocalAddress || isMulticastAddress`
/// plus the IPv6 unique-local range `fc00::/7`.
fn is_private(a: IpAddr) -> bool {
    match a {
        IpAddr::V4(v4) => is_private_v4(v4),
        IpAddr::V6(v6) => match v6.to_ipv4_mapped() {
            Some(v4) => is_private_v4(v4),
            None => is_private_v6(v6),
        },
    }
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
        || (s[0] & 0xFFC0) == 0xFE80 // link-local
        || (s[0] & 0xFFC0) == 0xFEC0 // site-local (deprecated, Java still tests it)
        || (s[0] & 0xFE00) == 0xFC00 // unique local
}

// ------------------------------------------------------------------ the HTTP client

fn env_nonempty(names: &[&str]) -> Option<String> {
    names.iter().find_map(|n| std::env::var(n).ok().filter(|v| !v.trim().is_empty()))
}

/// The proxy URL for this request, from the environment, unless `NO_PROXY` / loopback excludes the host.
fn proxy_for(uri: &Uri) -> Option<String> {
    let host = uri.host.as_deref()?;
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    if bare.eq_ignore_ascii_case("localhost") || bare.parse::<IpAddr>().map(|ip| ip.is_loopback()).unwrap_or(false) {
        return None;
    }
    if no_proxy_matches(bare) {
        return None;
    }
    if uri.scheme == "https" {
        env_nonempty(&["HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"])
    } else {
        env_nonempty(&["HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"])
    }
}

fn no_proxy_matches(host: &str) -> bool {
    let Some(list) = env_nonempty(&["NO_PROXY", "no_proxy"]) else { return false };
    let host_l = host.to_ascii_lowercase();
    let ip = host.parse::<IpAddr>().ok();
    list.split(',').map(str::trim).filter(|e| !e.is_empty()).any(|e| {
        if e == "*" {
            return true;
        }
        if let (Some(ip), Some((net, bits))) = (ip, e.split_once('/'))
            && let (Ok(net), Ok(bits)) = (net.parse::<IpAddr>(), bits.parse::<u32>())
        {
            return cidr_contains(net, bits, ip);
        }
        let e = e.trim_start_matches("*.").trim_start_matches('.').to_ascii_lowercase();
        host_l == e || host_l.ends_with(&format!(".{e}"))
    })
}

fn cidr_contains(net: IpAddr, bits: u32, ip: IpAddr) -> bool {
    match (net, ip) {
        (IpAddr::V4(n), IpAddr::V4(i)) if bits <= 32 => {
            let mask = if bits == 0 { 0 } else { u32::MAX << (32 - bits) };
            u32::from(n) & mask == u32::from(i) & mask
        }
        (IpAddr::V6(n), IpAddr::V6(i)) if bits <= 128 => {
            let mask = if bits == 0 { 0 } else { u128::MAX << (128 - bits) };
            u128::from(n) & mask == u128::from(i) & mask
        }
        _ => false,
    }
}

/// The CA bundle to trust instead of the built-in roots: `SSL_CERT_FILE`, or the sandbox's bundle.
fn ca_bundle() -> Option<Vec<ureq::tls::Certificate<'static>>> {
    let path = std::env::var("SSL_CERT_FILE").ok().filter(|p| !p.is_empty()).unwrap_or_else(|| "/root/.ccr/ca-bundle.crt".to_string());
    let pem = std::fs::read(path).ok()?;
    let certs: Vec<_> = ureq::tls::parse_pem(&pem)
        .filter_map(|i| match i {
            Ok(ureq::tls::PemItem::Certificate(c)) => Some(c),
            _ => None,
        })
        .collect();
    (!certs.is_empty()).then_some(certs)
}

fn agent_for(uri: &Uri) -> ureq::Agent {
    let proxy = proxy_for(uri).and_then(|p| ureq::Proxy::new(&p).ok());
    let mut tls = ureq::tls::TlsConfig::builder();
    if let Some(certs) = ca_bundle() {
        tls = tls.root_certs(ureq::tls::RootCerts::Specific(Arc::new(certs)));
    }
    let config = ureq::Agent::config_builder()
        .max_redirects(0) // each hop is checked here
        .http_status_as_error(false)
        .proxy(proxy)
        .tls_config(tls.build())
        .timeout_connect(Some(Duration::from_secs(10)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        .timeout_recv_body(Some(Duration::from_secs(120)))
        .build();
    config.into()
}
