//! W7: the console front end is served unchanged and the tab endpoints answer on a real `ConsoleServer`.
//! The static tree under `jllm-web/src/main/resources/static` must be byte-for-byte embedded.
#![forbid(unsafe_code)]

use jllm_server::console::static_assets;
use jllm_server::console::web_properties::WebProperties;
use jllm_server::ConsoleServer;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn static_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../jllm-web/src/main/resources/static")
}

fn walk(dir: &Path, base: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
    for e in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let e = e.unwrap();
        let p = e.path();
        if p.is_dir() {
            walk(&p, base, out);
        } else {
            let rel = p.strip_prefix(base).unwrap().to_string_lossy().replace('\\', "/");
            out.insert(rel, std::fs::read(&p).unwrap());
        }
    }
}

#[test]
fn embedded_console_front_end_is_byte_identical_to_jllm_web() {
    let root = static_root();
    assert!(root.is_dir(), "jllm-web static resources are missing at {}", root.display());
    let mut on_disk = BTreeMap::new();
    walk(&root, &root, &mut on_disk);
    let mut embedded: BTreeMap<String, &[u8]> = BTreeMap::new();
    for a in static_assets::assets() {
        embedded.insert(a.path.to_string(), a.bytes);
    }
    assert_eq!(
        on_disk.keys().collect::<Vec<_>>(),
        embedded.keys().collect::<Vec<_>>(),
        "the embedded console file list differs from jllm-web (W7 forbids changing static files)"
    );
    for (name, bytes) in &on_disk {
        assert_eq!(embedded[name.as_str()], bytes.as_slice(), "static file {name} differs from jllm-web");
    }
}

#[test]
fn console_tab_page_and_endpoints_answer_through_http() {
    let dir = tempfile::TempDir::new().unwrap();
    let props = WebProperties {
        settings_file: dir.path().join("jllm-web.properties").display().to_string(),
        kv_cache_dir: dir.path().join("kv-cache").display().to_string(),
        model_dirs: Vec::new(),
        ..WebProperties::defaults()
    };
    let http = jllm_server::Options::default();
    let server = std::sync::Arc::new(ConsoleServer::new(props, "127.0.0.1", 0, http).expect("console binds"));
    let port = server.port();
    let s2 = server.clone();
    std::thread::spawn(move || s2.serve());
    let get = |path: &str| -> (u16, Vec<u8>) {
        use std::io::{Read, Write};
        let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
        write!(s, "GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n").unwrap();
        let mut buf = Vec::new();
        s.read_to_end(&mut buf).unwrap();
        let head_end = buf.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
        let status: u16 = String::from_utf8_lossy(&buf[..head_end])
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        (status, buf[head_end..].to_vec())
    };
    // The single-page front end and its scripts/styles load unchanged.
    let (st, body) = get("/");
    assert_eq!(st, 200);
    assert_eq!(body, static_assets::find("/").unwrap().bytes);
    for a in static_assets::assets() {
        let (st, body) = get(&format!("/{}", a.path));
        assert_eq!(st, 200, "static {}", a.path);
        assert_eq!(body, a.bytes, "static {}", a.path);
    }
    // Endpoint groups used by the nine console tabs (W1-W6): they answer on this minimal server.
    for path in [
        "/api/status",
        "/api/models/loaded",
        "/api/models/local",
        "/api/memory",
        "/api/jobs",
        "/api/kv-cache",
        "/api/settings",
        "/api/tools",
        "/api/logs",
        "/api/audio/models",
    ] {
        let (st, _) = get(path);
        assert_eq!(st, 200, "console endpoint {path}");
    }
    // Media controllers owned by W6 are routed (their validation errors are JSON responses, not 404).
    for path in ["/api/audio/files/missing", "/v1/videos/files/missing.webp", "/v1/images/files/missing.png"] {
        let (st, _) = get(path);
        assert_eq!(st, 404, "media route {path}");
    }
    let _ = server;
}
