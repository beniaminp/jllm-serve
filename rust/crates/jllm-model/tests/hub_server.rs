//! H1 against a local `std::net` HTTP server (`GgufHubTest` covers the file selection in the unit tests of `hub.rs`):
//! the listing, a redirect to another host that must not carry `Authorization`, `Range` resume of an `.incomplete` file
//! (re-hashed from disk), a server that ignores `Range`, a SHA-256 mismatch (one fresh start, then an error), 416 as
//! "complete", retries of 5xx and 429 with `Retry-After`, no retry of 404, the stall watchdog, shard selection from the
//! index and the GGUF download. One test at the end is `#[ignore]`d: the real Hub (`cargo test -p jllm-model --test
//! hub_server -- --ignored`), through the environment's proxy and CA bundle.

use jllm_model::hub::{HttpStatusError, HuggingFaceHub, ProxyMode, RepoFile};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
#[allow(dead_code)]
struct Req {
    method: String,
    path: String,
    headers: HashMap<String, String>,
}

type Handler = dyn Fn(&Req, &mut TcpStream) + Send + Sync;

struct Server {
    port: u16,
    log: Arc<Mutex<Vec<Req>>>,
}

impl Server {
    /// Serves every connection on its own thread with `handler`, which writes the whole response (and closes by returning).
    fn start(handler: impl Fn(&Req, &mut TcpStream) + Send + Sync + 'static) -> Server {
        let l = TcpListener::bind("0.0.0.0:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let log = Arc::new(Mutex::new(Vec::new()));
        let (h, lg): (Arc<Handler>, _) = (Arc::new(handler), log.clone());
        std::thread::spawn(move || {
            for s in l.incoming() {
                let Ok(mut s) = s else { continue };
                let (h, lg) = (h.clone(), lg.clone());
                std::thread::spawn(move || {
                    let mut r = BufReader::new(s.try_clone().unwrap());
                    let mut line = String::new();
                    if r.read_line(&mut line).unwrap_or(0) == 0 {
                        return;
                    }
                    let mut parts = line.split_whitespace();
                    let (method, path) = (parts.next().unwrap_or("").to_string(), parts.next().unwrap_or("").to_string());
                    let mut headers = HashMap::new();
                    loop {
                        let mut l = String::new();
                        if r.read_line(&mut l).unwrap_or(0) == 0 || l.trim().is_empty() {
                            break;
                        }
                        if let Some((k, v)) = l.split_once(':') {
                            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
                        }
                    }
                    let req = Req { method, path, headers };
                    lg.lock().unwrap().push(req.clone());
                    h(&req, &mut s);
                    let _ = s.flush();
                });
            }
        });
        Server { port, log }
    }

    fn requests(&self) -> Vec<Req> {
        self.log.lock().unwrap().clone()
    }

    fn url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }
}

fn respond(s: &mut TcpStream, status: &str, headers: &[(&str, String)], body: &[u8]) {
    let mut h = format!("HTTP/1.1 {status}\r\nConnection: close\r\nContent-Length: {}\r\n", body.len());
    for (k, v) in headers {
        h += &format!("{k}: {v}\r\n");
    }
    h += "\r\n";
    let _ = s.write_all(h.as_bytes());
    let _ = s.write_all(body);
}

fn sha(b: &[u8]) -> String {
    Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect()
}

fn data(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i * 7 + i / 251) as u8).collect()
}

fn hub(s: &Server, token: Option<&str>) -> HuggingFaceHub {
    let mut h = HuggingFaceHub::with(Some(&s.url()), token, 5000).unwrap();
    h.set_proxy_mode(ProxyMode::None);
    h.set_backoff_millis(10);
    h.set_quiet(true);
    h
}

/// A file server: `/org/m/resolve/main/<name>` serves `content`, honouring `Range` when `ranges`.
fn file_server(content: Vec<u8>, ranges: bool) -> Server {
    Server::start(move |req, s| {
        if let Some(r) = req.headers.get("range").filter(|_| ranges) {
            let from: usize = r.trim_start_matches("bytes=").trim_end_matches('-').parse().unwrap();
            if from >= content.len() {
                return respond(s, "416 Range Not Satisfiable", &[], b"");
            }
            return respond(s, "206 Partial Content", &[("Content-Range", format!("bytes {from}-{}/{}", content.len() - 1, content.len()))], &content[from..]);
        }
        respond(s, "200 OK", &[], &content)
    })
}

fn file(name: &str, content: &[u8], with_sha: bool) -> RepoFile {
    let h = sha(content);
    RepoFile::new(name, content.len() as i64, if with_sha { Some(&h) } else { None })
}

// ------------------------------------------------------------------ listing

fn listing_json(files: &[(&str, &[u8], bool)]) -> String {
    let sib: Vec<String> = files
        .iter()
        .map(|(n, c, lfs)| if *lfs { format!(r#"{{"rfilename":"{n}","size":{},"lfs":{{"sha256":"{}","size":{},"pointerSize":134}}}}"#, 134, sha(c), c.len()) } else { format!(r#"{{"rfilename":"{n}","size":{}}}"#, c.len()) })
        .collect();
    format!(r#"{{"id":"org/m","sha":"0123abcd","siblings":[{}]}}"#, sib.join(","))
}

#[test]
fn the_listing_gives_sizes_oids_and_the_commit() {
    let (a, b): (&[u8], &[u8]) = (b"{\"x\":1}", &[1u8; 1000]);
    let body = listing_json(&[("config.json", a, false), ("model.safetensors", b, true)]);
    let s = Server::start(move |req, s| {
        if req.path == "/api/models/org/m/revision/refs%2Fpr%2F1?blobs=true" {
            respond(s, "200 OK", &[("Content-Type", "application/json".into())], body.as_bytes())
        } else {
            respond(s, "404 Not Found", &[], b"no")
        }
    });
    let h = hub(&s, Some("secret"));
    let l = h.list_files("org/m", "refs/pr/1").unwrap();
    assert_eq!(l.len(), 2);
    assert_eq!(l[0], RepoFile::new("config.json", 7, None));
    assert_eq!((l[1].size, l[1].sha256.as_deref()), (1000, Some(sha(b).as_str())), "an LFS file reports the lfs size and oid");
    assert_eq!(h.commit_sha("org/m", "refs/pr/1").unwrap().as_deref(), Some("0123abcd"));
    assert!(h.cached_listing("org/m", "refs/pr/1").is_some() && h.cached_listing("org/m", "main").is_none());
    h.list_files("org/m", "refs/pr/1").unwrap();
    let reqs = s.requests();
    assert_eq!(reqs.len(), 1, "the second listing came from the cache");
    assert_eq!(reqs[0].headers.get("authorization").map(String::as_str), Some("Bearer secret"), "the token goes to a loopback mirror");
    assert!(reqs[0].headers["user-agent"].starts_with("jllm-serve/"));
}

#[test]
fn listing_errors() {
    let s = Server::start(|req, s| match req.path.as_str() {
        p if p.contains("/gated/") => respond(s, "401 Unauthorized", &[], b"gated"),
        p if p.contains("/junk/") => respond(s, "200 OK", &[], b"<html>"),
        p if p.contains("/nosib/") => respond(s, "200 OK", &[], b"{}"),
        _ => respond(s, "404 Not Found", &[], b"nope"),
    });
    let h = hub(&s, None);
    let e = h.list_files("org/gated", "main").err().unwrap();
    assert!(e.to_string().contains("returned HTTP 401 (gated/private repo? set HF_TOKEN): gated"), "{e}");
    assert_eq!(HttpStatusError::of(&e).unwrap().status, 401);
    assert!(HttpStatusError::of(&e).unwrap().is_permanent());
    assert_eq!(s.requests().len(), 1, "a 4xx is not retried");
    assert!(h.list_files("junk/x", "main").err().unwrap().to_string().contains("returned invalid JSON"));
    assert!(h.list_files("nosib/x", "main").err().unwrap().to_string().contains("no 'siblings'"));
    let h2 = hub(&s, Some("t"));
    assert!(h2.list_files("org/gated", "main").err().unwrap().to_string().contains("(is HF_TOKEN valid and allowed to read this repo?)"));
}

#[test]
fn server_errors_and_429_are_retried() {
    let n = Arc::new(Mutex::new(0));
    let body = listing_json(&[("config.json", b"{}", false)]);
    let n2 = n.clone();
    let s = Server::start(move |_, s| {
        let mut c = n2.lock().unwrap();
        *c += 1;
        match *c {
            1 => respond(s, "503 Service Unavailable", &[], b"busy"),
            2 => respond(s, "429 Too Many Requests", &[("Retry-After", "0".into())], b"slow down"),
            _ => respond(s, "200 OK", &[], body.as_bytes()),
        }
    });
    let h = hub(&s, None);
    assert_eq!(h.list_files("org/m", "main").unwrap().len(), 1);
    assert_eq!(s.requests().len(), 3);
    // a server that never recovers: five attempts, then the last status
    let s = Server::start(|_, s| respond(s, "500 Internal Server Error", &[], b"boom"));
    let e = hub(&s, None).list_files("org/m", "main").err().unwrap();
    assert_eq!(HttpStatusError::of(&e).unwrap().status, 500);
    assert_eq!(s.requests().len(), 5);
}

// ------------------------------------------------------------------ downloads

#[test]
fn a_download_is_verified_and_atomic() {
    let content = data(300_000);
    let s = file_server(content.clone(), true);
    let h = hub(&s, None);
    let d = tempfile::tempdir().unwrap();
    h.download_file("org/m", "main", &file("sub/dir/weights.bin", &content, true), d.path()).unwrap();
    assert_eq!(std::fs::read(d.path().join("sub/dir/weights.bin")).unwrap(), content);
    assert!(!d.path().join("sub/dir/weights.bin.incomplete").exists());
    assert_eq!(s.requests()[0].path, "/org/m/resolve/main/sub/dir/weights.bin");
    // a second call finds it complete and asks nothing
    h.download_file("org/m", "main", &file("sub/dir/weights.bin", &content, true), d.path()).unwrap();
    assert_eq!(s.requests().len(), 1);
    // a hostile name may not leave the directory
    let e = h.download_file("org/m", "main", &file("../escape.bin", &content, false), d.path()).err().unwrap();
    assert!(e.to_string().contains("refusing to write outside model dir"), "{e}");
}

#[test]
fn a_partial_file_is_resumed_with_range_and_rehashed() {
    let content = data(500_000);
    let s = file_server(content.clone(), true);
    let h = hub(&s, None);
    let d = tempfile::tempdir().unwrap();
    std::fs::write(d.path().join("w.bin.incomplete"), &content[..123_456]).unwrap();
    h.download_file("org/m", "main", &file("w.bin", &content, true), d.path()).unwrap();
    assert_eq!(std::fs::read(d.path().join("w.bin")).unwrap(), content, "the sha256 over the old and the new bytes matched");
    let reqs = s.requests();
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].headers.get("range").map(String::as_str), Some("bytes=123456-"));
}

#[test]
fn a_server_that_ignores_range_restarts_the_file() {
    let content = data(200_000);
    let s = file_server(content.clone(), false);
    let h = hub(&s, None);
    let d = tempfile::tempdir().unwrap();
    std::fs::write(d.path().join("w.bin.incomplete"), &content[..50_000]).unwrap();
    h.download_file("org/m", "main", &file("w.bin", &content, true), d.path()).unwrap();
    assert_eq!(std::fs::read(d.path().join("w.bin")).unwrap(), content, "a 200 answer to a Range request starts over (the hash too)");
}

#[test]
fn a_partial_file_longer_than_the_file_starts_over() {
    let content = data(10_000);
    let s = file_server(content.clone(), true);
    let h = hub(&s, None);
    let d = tempfile::tempdir().unwrap();
    std::fs::write(d.path().join("w.bin.incomplete"), data(20_000)).unwrap();
    h.download_file("org/m", "main", &file("w.bin", &content, true), d.path()).unwrap();
    assert_eq!(std::fs::read(d.path().join("w.bin")).unwrap(), content);
    assert!(!s.requests()[0].headers.contains_key("range"));
}

#[test]
fn a_416_for_a_complete_partial_file_means_done() {
    let content = data(70_000);
    let s = file_server(content.clone(), true);
    let h = hub(&s, None);
    let d = tempfile::tempdir().unwrap();
    std::fs::write(d.path().join("w.bin.incomplete"), &content).unwrap();
    h.download_file("org/m", "main", &file("w.bin", &content, true), d.path()).unwrap();
    assert_eq!(std::fs::read(d.path().join("w.bin")).unwrap(), content);
    let r = s.requests();
    assert_eq!((r.len(), r[0].headers.get("range").map(String::as_str)), (1, Some("bytes=70000-")));
    // with an unknown size the 416 alone is the evidence
    let d2 = tempfile::tempdir().unwrap();
    std::fs::write(d2.path().join("u.bin.incomplete"), &content).unwrap();
    h.download_file("org/m", "main", &RepoFile::new("u.bin", -1, None), d2.path()).unwrap();
    assert_eq!(std::fs::read(d2.path().join("u.bin")).unwrap(), content);
}

#[test]
fn a_416_for_a_partial_file_of_the_wrong_size_is_an_error() {
    // the server says the range is not satisfiable but the file on disk is not the whole file: not "complete"
    let s = Server::start(|_, s| respond(s, "416 Range Not Satisfiable", &[], b""));
    let h = hub(&s, None);
    let d = tempfile::tempdir().unwrap();
    std::fs::write(d.path().join("w.bin.incomplete"), data(10)).unwrap();
    let e = h.download_file("org/m", "main", &RepoFile::new("w.bin", 100, None), d.path()).err().unwrap();
    assert_eq!(HttpStatusError::of(&e).unwrap().status, 416, "{e}");
    assert!(!d.path().join("w.bin").exists());
}

#[test]
fn a_sha256_mismatch_downloads_once_more_then_fails() {
    let content = data(40_000);
    let s = file_server(content.clone(), true);
    let h = hub(&s, None);
    let d = tempfile::tempdir().unwrap();
    let mut f = file("w.bin", &content, true);
    f.sha256 = Some("0".repeat(64));
    let e = h.download_file("org/m", "main", &f, d.path()).err().unwrap().to_string();
    assert!(e.starts_with("w.bin: sha256 mismatch, got ") && e.ends_with(&format!("expected {}", "0".repeat(64))), "{e}");
    assert_eq!(s.requests().len(), 2, "one restart from byte 0 before giving up");
    assert!(!d.path().join("w.bin").exists() && !d.path().join("w.bin.incomplete").exists(), "nothing corrupt is left");
    // a corrupt partial file is detected the same way and replaced by a fresh download
    let d = tempfile::tempdir().unwrap();
    let mut bad = content[..20_000].to_vec();
    bad[5] ^= 0xff;
    std::fs::write(d.path().join("w.bin.incomplete"), bad).unwrap();
    h.download_file("org/m", "main", &file("w.bin", &content, true), d.path()).unwrap();
    assert_eq!(std::fs::read(d.path().join("w.bin")).unwrap(), content);
}

#[test]
fn a_short_body_is_a_size_mismatch() {
    let content = data(1000);
    let s = file_server(content.clone(), true);
    let h = hub(&s, None);
    let d = tempfile::tempdir().unwrap();
    let mut f = file("w.bin", &content, false);
    f.size = 2000;
    let e = h.download_file("org/m", "main", &f, d.path()).err().unwrap().to_string();
    assert!(e.contains("size mismatch, got 1000 expected 2000"), "{e}");
}

#[test]
fn a_404_is_not_retried() {
    let s = Server::start(|_, s| respond(s, "404 Not Found", &[], b"missing"));
    let h = hub(&s, None);
    let d = tempfile::tempdir().unwrap();
    let e = h.download_file("org/m", "main", &RepoFile::new("w.bin", 5, None), d.path()).err().unwrap();
    assert!(e.to_string().contains("returned HTTP 404") && e.to_string().contains("missing"), "{e}");
    assert_eq!(s.requests().len(), 1);
}

#[test]
fn a_dropped_connection_resumes_where_it_stopped() {
    let content = data(400_000);
    let c2 = content.clone();
    let n = Arc::new(Mutex::new(0));
    let s = Server::start(move |req, s| {
        let k = {
            let mut g = n.lock().unwrap();
            *g += 1;
            *g
        };
        let from: usize = req.headers.get("range").map_or(0, |r| r.trim_start_matches("bytes=").trim_end_matches('-').parse().unwrap());
        let tail = &c2[from..];
        let status = if from > 0 { "206 Partial Content" } else { "200 OK" };
        // the first answer promises everything and sends a third, then drops
        let head = format!("HTTP/1.1 {status}\r\nConnection: close\r\nContent-Length: {}\r\n\r\n", tail.len());
        let _ = s.write_all(head.as_bytes());
        let send = if k == 1 { tail.len() / 3 } else { tail.len() };
        let _ = s.write_all(&tail[..send]);
    });
    let h = hub(&s, None);
    let d = tempfile::tempdir().unwrap();
    h.download_file("org/m", "main", &file("w.bin", &content, true), d.path()).unwrap();
    assert_eq!(std::fs::read(d.path().join("w.bin")).unwrap(), content);
    let r = s.requests();
    assert_eq!(r.len(), 2);
    assert!(r[1].headers["range"].starts_with("bytes=") && r[1].headers["range"] != "bytes=0-", "{:?}", r[1].headers);
}

#[test]
fn a_stalled_body_is_cut_off_by_the_watchdog() {
    let content = data(100_000);
    let s = Server::start(move |_, s| {
        let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", content.len());
        let _ = s.write_all(head.as_bytes());
        let _ = s.write_all(&content[..1000]);
        let _ = s.flush();
        std::thread::sleep(Duration::from_secs(8)); // never sends the rest in time
    });
    let mut h = hub(&s, None);
    h.set_timeout_millis(300).unwrap();
    let d = tempfile::tempdir().unwrap();
    let t = Instant::now();
    let e = h.download_file("org/m", "main", &RepoFile::new("w.bin", 100_000, None), d.path()).err().unwrap().to_string();
    assert!(e.contains("no data received for 300 ms"), "{e}");
    assert!(t.elapsed() < Duration::from_secs(6), "gave up after the retries, not after the server's sleep: {:?}", t.elapsed());
    assert_eq!(std::fs::metadata(d.path().join("w.bin.incomplete")).unwrap().len(), 1000, "the bytes that did arrive are kept for a resume");
    assert_eq!(s.requests().len(), 5);
}

// ------------------------------------------------------------------ redirects and the token

#[test]
fn the_token_does_not_follow_a_redirect_to_another_host() {
    let content = data(30_000);
    let cdn = file_server(content.clone(), true);
    let cdn_port = cdn.port;
    // the hub is 127.0.0.1, the CDN "localhost": another host name, so no Authorization may reach it
    let hub_srv = Server::start(move |req, s| {
        if req.path.contains("/resolve/") {
            respond(s, "302 Found", &[("Location", format!("http://localhost:{cdn_port}/cdn/blob?sig=1"))], b"");
        } else {
            respond(s, "404 Not Found", &[], b"");
        }
    });
    let h = hub(&hub_srv, Some("hf_secret"));
    let d = tempfile::tempdir().unwrap();
    h.download_file("org/m", "main", &file("w.bin", &content, true), d.path()).unwrap();
    assert_eq!(std::fs::read(d.path().join("w.bin")).unwrap(), content);
    let hub_reqs = hub_srv.requests();
    assert_eq!(hub_reqs[0].headers.get("authorization").map(String::as_str), Some("Bearer hf_secret"));
    let cdn_reqs = cdn.requests();
    assert_eq!(cdn_reqs[0].path, "/cdn/blob?sig=1");
    assert!(!cdn_reqs[0].headers.contains_key("authorization"), "the CDN must not see the token: {:?}", cdn_reqs[0].headers);
    // a Range resume follows the same redirect and still sends no token
    let d = tempfile::tempdir().unwrap();
    std::fs::write(d.path().join("w.bin.incomplete"), &content[..1000]).unwrap();
    h.download_file("org/m", "main", &file("w.bin", &content, true), d.path()).unwrap();
    let last = cdn.requests().pop().unwrap();
    assert_eq!(last.headers.get("range").map(String::as_str), Some("bytes=1000-"));
    assert!(!last.headers.contains_key("authorization"));
}

#[test]
fn redirects_are_bounded_and_need_a_location() {
    let s = Server::start(|req, s| respond(s, "302 Found", &[("Location", req.path.clone())], b""));
    let h = hub(&s, None);
    let e = h.list_files("org/m", "main").err().unwrap().to_string();
    assert!(e.contains("too many redirects"), "{e}");
    assert_eq!(s.requests().len(), 5 * 11, "11 hops per attempt, 5 attempts");
    let s = Server::start(|_, s| respond(s, "302 Found", &[], b""));
    assert!(hub(&s, None).list_files("org/m", "main").err().unwrap().to_string().contains("redirect without Location"));
}

#[test]
fn a_relative_redirect_stays_on_the_hub_and_keeps_the_token() {
    let content = data(5000);
    let c2 = content.clone();
    let s = Server::start(move |req, s| {
        if req.path.starts_with("/org/m/resolve/") {
            respond(s, "307 Temporary Redirect", &[("Location", "/blobs/abc".into())], b"")
        } else {
            respond(s, "200 OK", &[], &c2)
        }
    });
    let h = hub(&s, Some("tok"));
    let d = tempfile::tempdir().unwrap();
    h.download_file("org/m", "main", &file("w.bin", &content, true), d.path()).unwrap();
    let r = s.requests();
    assert_eq!(r[1].path, "/blobs/abc");
    assert_eq!(r[1].headers.get("authorization").map(String::as_str), Some("Bearer tok"), "same host: the token stays");
}

// ------------------------------------------------------------------ whole repositories

fn repo_server(files: Vec<(String, Vec<u8>)>) -> Server {
    let listing = {
        let sib: Vec<String> = files.iter().map(|(n, c)| format!(r#"{{"rfilename":"{n}","size":{},"lfs":{{"sha256":"{}","size":{}}}}}"#, c.len(), sha(c), c.len())).collect();
        format!(r#"{{"sha":"cafe","siblings":[{}]}}"#, sib.join(","))
    };
    Server::start(move |req, s| {
        if req.path.starts_with("/api/models/") {
            return respond(s, "200 OK", &[], listing.as_bytes());
        }
        let name = req.path.trim_start_matches("/org/m/resolve/main/");
        match files.iter().find(|(n, _)| n == name) {
            Some((_, c)) => respond(s, "200 OK", &[], c),
            None => respond(s, "404 Not Found", &[], b""),
        }
    })
}

#[test]
fn download_fetches_the_metadata_and_exactly_the_indexed_shards() {
    let index = br#"{"weight_map":{"a":"model-00002-of-00002.safetensors","b":"model-00001-of-00002.safetensors"}}"#.to_vec();
    let files = vec![
        ("config.json".to_string(), b"{}".to_vec()),
        ("tokenizer.json".to_string(), b"{\"t\":1}".to_vec()),
        ("model.safetensors.index.json".to_string(), index),
        ("model-00001-of-00002.safetensors".to_string(), data(2000)),
        ("model-00002-of-00002.safetensors".to_string(), data(3000)),
        ("consolidated.safetensors".to_string(), data(9000)),
        ("README.md".to_string(), b"hi".to_vec()),
    ];
    let s = repo_server(files.clone());
    let h = hub(&s, None);
    let d = tempfile::tempdir().unwrap();
    h.download("org/m", "main", d.path()).unwrap();
    let mut got: Vec<String> = std::fs::read_dir(d.path()).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().to_string()).collect();
    got.sort();
    assert_eq!(got, ["config.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "model.safetensors.index.json", "tokenizer.json"], "no README, no consolidated.safetensors");
    assert_eq!(std::fs::read(d.path().join("model-00002-of-00002.safetensors")).unwrap(), data(3000));
    // everything is up to date the second time: only the listing is cached, no file is asked for again
    let n = s.requests().len();
    h.download("org/m", "main", d.path()).unwrap();
    assert_eq!(s.requests().len(), n);
    // a shard the index names but the repository lacks
    let s2 = repo_server(files[..4].to_vec());
    let d2 = tempfile::tempdir().unwrap();
    let e = hub(&s2, None).download("org/m", "main", d2.path()).err().unwrap().to_string();
    assert!(e.contains("has no model-00002-of-00002.safetensors although model.safetensors.index.json lists it"), "{e}");
}

#[test]
fn download_of_a_single_file_checkpoint_and_the_missing_one() {
    let files = vec![("config.json".to_string(), b"{}".to_vec()), ("model.safetensors".to_string(), data(1234))];
    let s = repo_server(files);
    let d = tempfile::tempdir().unwrap();
    hub(&s, None).download("org/m", "main", d.path()).unwrap();
    assert!(d.path().join("model.safetensors").is_file());
    let s = repo_server(vec![("config.json".to_string(), b"{}".to_vec()), ("x.gguf".to_string(), data(10))]);
    let e = hub(&s, None).download("org/m", "main", tempfile::tempdir().unwrap().path()).err().unwrap().to_string();
    assert!(e.contains("has no model.safetensors (and no model.safetensors.index.json): only safetensors checkpoints are supported"), "{e}");
}

#[test]
fn download_gguf_takes_the_selected_file_and_its_parts_only() {
    let files = vec![
        ("M-Q4_K_M-00001-of-00002.gguf".to_string(), data(1500)),
        ("M-Q4_K_M-00002-of-00002.gguf".to_string(), data(1600)),
        ("M-Q8_0.gguf".to_string(), data(5000)),
        ("mmproj-F16.gguf".to_string(), data(100)),
    ];
    let s = repo_server(files);
    let h = hub(&s, None);
    let d = tempfile::tempdir().unwrap();
    let first = h.download_gguf("org/m", "main", d.path(), None, Some("Q4_K_M")).unwrap();
    assert_eq!(first, d.path().join("M-Q4_K_M-00001-of-00002.gguf"));
    assert_eq!(std::fs::read(d.path().join("M-Q4_K_M-00002-of-00002.gguf")).unwrap(), data(1600));
    assert!(!d.path().join("M-Q8_0.gguf").exists());
    let e = h.download_gguf("org/m", "main", d.path(), None, None).err().unwrap().to_string();
    assert!(e.starts_with("org/m: more than one GGUF file matches"), "{e}");
}

#[test]
fn the_free_disk_check_refuses_a_download_that_cannot_fit() {
    let huge = format!(r#"{{"sha":"x","siblings":[{{"rfilename":"model.safetensors","size":{},"lfs":{{"sha256":"{}","size":{}}}}}]}}"#, 1u64 << 60, "0".repeat(64), 1u64 << 60);
    let s = Server::start(move |_, s| respond(s, "200 OK", &[], huge.as_bytes()));
    let d = tempfile::tempdir().unwrap();
    let e = hub(&s, None).download("org/m", "main", d.path()).err().unwrap().to_string();
    assert!(e.starts_with("need ") && e.contains(" GB for org/m but only ") && e.contains("--low-disk"), "{e}");
}

// ------------------------------------------------------------------ the real Hub

/// `config.json` of Qwen/Qwen3-0.6B through the environment's proxy and CA bundle. Ignored by default (it needs the
/// network): `cargo test -p jllm-model --test hub_server -- --ignored`.
#[test]
#[ignore = "needs the network"]
fn live_download_of_a_small_file() {
    let mut h = HuggingFaceHub::with(None, None, 60_000).unwrap();
    h.set_quiet(true);
    let d = tempfile::tempdir().unwrap();
    let p = h.ensure("Qwen/Qwen3-0.6B", "main", d.path(), "config.json").unwrap();
    let text = std::fs::read_to_string(p).unwrap();
    assert!(text.contains("\"model_type\": \"qwen3\""), "{text}");
    let sha = h.commit_sha("Qwen/Qwen3-0.6B", "main").unwrap().unwrap();
    assert_eq!(sha.len(), 40);
    // and a model the Hub does not have gives a clean 404
    let e = h.list_files("jllm-serve-test/does-not-exist-123", "main").err().unwrap();
    assert!(HttpStatusError::of(&e).is_some_and(|s| s.status == 404 || s.status == 401), "{e}");
}

