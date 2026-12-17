//! Console integration checks (W1/W2): static assets and their headers (docs/29), the API-key filter, settings
//! endpoints, jobs/model validation, local model listing/deletion, KV-cache views and the explicit `Unsupported`
//! stubs for the later console packages. Mirrors `jllm-web/src/test/java/org/robomiri/jllm/web/WebApiTest.java`.

use flate2::read::GzDecoder;
use jllm_server::console::static_assets;
use jllm_server::{ConsoleServer, Options, WebProperties};
use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

const AUTH: &str = "Bearer secret";

struct Console {
    dir: tempfile::TempDir,
    server: Arc<ConsoleServer>,
    port: u16,
}

#[derive(Debug)]
struct Resp {
    status: u16,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

impl Resp {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
    fn header(&self, k: &str) -> &str {
        self.headers.get(k).map(String::as_str).unwrap_or("")
    }
}

fn base_props(dir: &Path) -> WebProperties {
    WebProperties {
        settings_file: dir.join("jllm-web.properties").display().to_string(),
        kv_cache_dir: dir.join("kv-cache").display().to_string(),
        model_dirs: Vec::new(),
        ..WebProperties::defaults()
    }
}

fn start_with(props: WebProperties, initial_settings: Option<&str>) -> Console {
    let dir = tempfile::tempdir().unwrap();
    let mut props = props;
    if props.settings_file.is_empty() || !Path::new(&props.settings_file).is_absolute() {
        props.settings_file = dir.path().join("jllm-web.properties").display().to_string();
    }
    if !Path::new(&props.kv_cache_dir).is_absolute() {
        props.kv_cache_dir = dir.path().join("kv-cache").display().to_string();
    }
    if let Some(text) = initial_settings {
        std::fs::create_dir_all(Path::new(&props.settings_file).parent().unwrap()).unwrap();
        std::fs::write(&props.settings_file, text).unwrap();
    }
    let server = Arc::new(ConsoleServer::new(props, "127.0.0.1", 0, Options::defaults()).unwrap());
    let port = server.port();
    let s2 = server.clone();
    thread::spawn(move || s2.serve());
    Console { dir, server, port }
}

fn start() -> Console {
    let dir = tempfile::tempdir().unwrap();
    let props = base_props(dir.path());
    let c = start_with(props, None);
    // keep the temporary directory of base_props alive through the returned Console? start_with created its own
    // temp dir for the settings file; `dir` here only generated paths, so drop is harmless.
    drop(dir);
    c
}

fn exchange(port: u16, raw: &str) -> Resp {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
    s.write_all(raw.as_bytes()).unwrap();
    s.flush().unwrap();
    read_response(&mut s).unwrap()
}

fn read_line(s: &mut TcpStream) -> io::Result<Option<String>> {
    let mut v = Vec::new();
    let mut b = [0u8; 1];
    loop {
        match s.read(&mut b)? {
            0 => {
                if v.is_empty() {
                    return Ok(None);
                }
                break;
            }
            _ => {
                if b[0] == b'\n' {
                    if v.last() == Some(&b'\r') {
                        v.pop();
                    }
                    break;
                }
                v.push(b[0]);
            }
        }
    }
    Ok(Some(String::from_utf8_lossy(&v).into_owned()))
}

fn read_response(s: &mut TcpStream) -> io::Result<Resp> {
    let status_line = read_line(s)?.ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "closed before status"))?;
    let code: u16 = status_line.split(' ').nth(1).unwrap_or("0").parse().unwrap_or(0);
    let mut headers = HashMap::new();
    while let Some(line) = read_line(s)? {
        if line.is_empty() {
            break;
        }
        if let Some(c) = line.find(':') {
            headers.insert(line[..c].trim().to_lowercase(), line[c + 1..].trim().to_string());
        }
    }
    let mut body = Vec::new();
    if headers.get("transfer-encoding").map(String::as_str) == Some("chunked") {
        loop {
            let size = read_line(s)?.unwrap_or_default();
            let n = usize::from_str_radix(size.trim(), 16).unwrap_or(0);
            if n == 0 {
                let _ = read_line(s)?;
                break;
            }
            let mut chunk = vec![0u8; n];
            s.read_exact(&mut chunk)?;
            body.extend_from_slice(&chunk);
            let _ = read_line(s)?;
        }
    } else if let Some(len) = headers.get("content-length") {
        let n: usize = len.parse().unwrap_or(0);
        body.resize(n, 0);
        if n > 0 {
            s.read_exact(&mut body)?;
        }
    }
    Ok(Resp { status: code, headers, body })
}

fn req(port: u16, method: &str, path: &str, body: Option<&str>, headers: &[(&str, &str)]) -> Resp {
    let mut raw = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    for (k, v) in headers {
        raw.push_str(&format!("{k}: {v}\r\n"));
    }
    let b = body.map(str::as_bytes).unwrap_or(&[]);
    if body.is_some() {
        raw.push_str(&format!("Content-Length: {}\r\n", b.len()));
    }
    raw.push_str("\r\n");
    if let Some(b) = body {
        raw.push_str(b);
    }
    exchange(port, &raw)
}

impl Console {
    fn get(&self, path: &str) -> Resp {
        req(self.port, "GET", path, None, &[])
    }
    fn get_auth(&self, path: &str) -> Resp {
        req(self.port, "GET", path, None, &[("Authorization", AUTH)])
    }
    fn post_json(&self, path: &str, body: &str) -> Resp {
        req(self.port, "POST", path, Some(body), &[("Content-Type", "application/json")])
    }
    fn put_json(&self, path: &str, body: &str) -> Resp {
        req(self.port, "PUT", path, Some(body), &[("Content-Type", "application/json")])
    }
    fn delete(&self, path: &str) -> Resp {
        req(self.port, "DELETE", path, None, &[])
    }
}

impl Drop for Console {
    fn drop(&mut self) {
        self.server.close();
    }
}

fn check(ok: bool, what: &str) {
    assert!(ok, "{what}");
    println!("ok  {what}");
}

fn gunzip(b: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    GzDecoder::new(b).read_to_end(&mut out).unwrap();
    out
}

#[test]
fn static_console_files_and_headers_like_docs_29() {
    let c = start();
    let index = static_assets::find("/").unwrap().bytes;
    let r = c.get("/");
    check(
        r.status == 200
            && r.header("content-type") == "text/html"
            && r.header("cache-control") == "no-cache"
            && !r.header("last-modified").is_empty()
            && r.header("content-encoding").is_empty()
            && r.body == index,
        "GET / serves index.html with Cache-Control: no-cache and Last-Modified",
    );
    check(c.get("/index.html").body == index, "GET /index.html matches /");
    let css = c.get("/app.css");
    check(css.status == 200 && css.header("content-type") == "text/css" && css.body == static_assets::find("/app.css").unwrap().bytes, "GET /app.css -> text/css");

    let js = static_assets::find("/js/chat.js").unwrap();
    let plain = c.get("/js/chat.js");
    check(plain.status == 200 && plain.header("content-type") == "text/javascript" && plain.body == js.bytes && plain.header("content-encoding").is_empty(), "GET /js/chat.js without Accept-Encoding is plain");

    let gz = req(c.port, "GET", "/js/chat.js", None, &[("Accept-Encoding", "gzip, deflate")]);
    check(
        gz.status == 200 && gz.header("content-encoding") == "gzip" && gz.header("content-type") == "text/javascript" && gz.header("cache-control") == "no-cache" && gz.body.len() < js.bytes.len() && gunzip(&gz.body) == js.bytes,
        "GET /js/chat.js with Accept-Encoding: gzip -> gzip body that decodes to the file",
    );
    let gzq0 = req(c.port, "GET", "/js/chat.js", None, &[("Accept-Encoding", "gzip;q=0")]);
    check(gzq0.header("content-encoding").is_empty() && gzq0.body == js.bytes, "gzip;q=0 is not compressed");

    // below server.compression.min-response-size (2048): no gzip even when accepted
    let small = static_assets::find("/js/images-run.js").unwrap();
    check(small.bytes.len() < 2048, "images-run.js is smaller than 2048 bytes");
    let small_r = req(c.port, "GET", "/js/images-run.js", None, &[("Accept-Encoding", "gzip")]);
    check(small_r.status == 200 && small_r.header("content-encoding").is_empty() && small_r.body == small.bytes, "small JS file stays uncompressed");

    // JSON is not in server.compression.mime-types (the settings list is larger than 2048 bytes)
    let settings = req(c.port, "GET", "/api/settings", None, &[("Accept-Encoding", "gzip")]);
    check(
        settings.status == 200 && settings.header("content-type") == "application/json" && settings.header("content-encoding").is_empty() && settings.body.len() > 2048,
        "large JSON responses are never gzipped",
    );

    // If-Modified-Since -> 304 without body or Content-Encoding
    let lm = plain.header("last-modified").to_string();
    check(!lm.is_empty(), "js/chat.js has Last-Modified");
    let cond = req(c.port, "GET", "/js/chat.js", None, &[("If-Modified-Since", &lm), ("Accept-Encoding", "gzip")]);
    check(cond.status == 304 && cond.body.is_empty() && cond.header("content-encoding").is_empty() && cond.header("cache-control") == "no-cache", "If-Modified-Since -> 304 without body or Content-Encoding");
    let older = req(c.port, "GET", "/js/chat.js", None, &[("If-Modified-Since", "Thu, 01 Jan 1970 00:00:00 GMT"), ("Accept-Encoding", "gzip")]);
    check(older.status == 200 && older.header("content-encoding") == "gzip", "an older If-Modified-Since still gets the file (gzipped)");

    // every embedded asset is reachable, unchanged
    let mut all_ok = true;
    for a in static_assets::assets() {
        let r = c.get(&format!("/{}", a.path));
        if r.status != 200 || r.body != a.bytes {
            eprintln!("asset {} failed: status {}", a.path, r.status);
            all_ok = false;
        }
    }
    check(all_ok, "all 25 static files are served unchanged");
    check(c.get("/nope.js").status == 404, "an unknown static path is 404");
}

#[test]
fn api_key_filter_like_java_web_api_test() {
    let dir = tempfile::tempdir().unwrap();
    let mut props = base_props(dir.path());
    props.api_key = "secret".into();
    let c = start_with(props, None);
    let r = c.get("/v1/models");
    check(r.status == 401 && r.header("www-authenticate") == "Bearer" && r.text() == "{\"error\":{\"message\":\"missing or invalid API key\",\"type\":\"invalid_request_error\",\"code\":\"invalid_api_key\"}}", "no key -> 401 with the OpenAI-style body");
    let bad = req(c.port, "GET", "/api/status", None, &[("Authorization", "Bearer wrong")]);
    check(bad.status == 401, "wrong key -> 401 on /api/status");
    let ok = c.get_auth("/api/status");
    check(ok.status == 200 && ok.header("content-type") == "application/json", "Bearer secret -> 200");
    let v: jllm_base::Value = jllm_base::json::parse(&ok.text()).unwrap();
    check(
        v.get("apiKeyRequired").and_then(jllm_base::Value::as_bool) == Some(true)
            && v.get("loadedModels").and_then(jllm_base::Value::as_i64) == Some(0)
            && v.get("settingsFile").and_then(jllm_base::Value::as_str) == Some(c.server.settings().file().display().to_string().as_str()),
        "/api/status reports apiKeyRequired, loadedModels, settingsFile",
    );
    let page = c.get("/");
    check(page.status == 200, "the static console stays public with a key set");
    let lower = req(c.port, "GET", "/api/status", None, &[("Authorization", "bearer   secret  ")]);
    check(lower.status == 200, "Bearer scheme is matched case-insensitively and the key is trimmed");
    let options = req(c.port, "OPTIONS", "/api/status", None, &[]);
    check(options.status == 204, "OPTIONS is not filtered");
    let files = c.get("/v1/images/files/x.png");
    check(files.status != 401, "GET /v1/images/files/* is a public capability (no key required)");
    let mem = c.get("/api/memory");
    check(mem.status == 401, "GET /api/memory without a key is 401");
}

#[test]
fn weighted_kv_cache_real_model_list_page_memory_unload() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/golden/gguf-families/llama.gguf");
    if !fixture.is_file() {
        eprintln!("SKIPPED: {} is absent", fixture.display());
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let mut props = base_props(dir.path());
    props.settings_file = dir.path().join("jllm-web.properties").display().to_string();
    let c = start_with(props, None);
    let src = jllm_base::json::write(&jllm_base::Value::Str(std::fs::canonicalize(&fixture).unwrap().display().to_string()));
    let wait_load = |body: &str| -> jllm_base::Value {
        let r = c.post_json("/api/models/load", body);
        check(r.status == 200, &format!("POST /api/models/load accepted: {} {}", r.status, r.text()));
        let job = jllm_base::json::parse(&r.text()).unwrap();
        let id = job.get("id").and_then(jllm_base::Value::as_str).unwrap_or("").to_string();
        let deadline = std::time::Instant::now() + Duration::from_secs(60);
        loop {
            let v = jllm_base::json::parse(&c.get("/api/jobs").text()).unwrap();
            let j = v
                .as_array()
                .unwrap()
                .iter()
                .find(|j| j.get("id").and_then(jllm_base::Value::as_str) == Some(id.as_str()))
                .cloned()
                .unwrap();
            let state = j.get("state").and_then(jllm_base::Value::as_str).unwrap_or("").to_string();
            if state == "DONE" || state == "FAILED" || state == "CANCELLED" {
                return j;
            }
            if std::time::Instant::now() > deadline {
                return j;
            }
            thread::sleep(Duration::from_millis(20));
        }
    };
    let complete = |model: &str, prompt: &str, max_tokens: i64| -> Resp {
        let body = format!(
            "{{\"model\":\"{model}\",\"prompt\":{},\"max_tokens\":{max_tokens},\"temperature\":0}}",
            jllm_base::json::write(&jllm_base::Value::Str(prompt.to_string()))
        );
        c.post_json("/v1/completions", &body)
    };
    let system = std::iter::repeat_n("Item is a small wooden box that holds brass keys. ", 10).collect::<String>();
    // 1. Paged + mixed scheduler on two slots: answers served through the console API and `/api/memory` reports the paged pool.
    let body = format!(
        "{{\"source\":{src},\"id\":\"paged-real\",\"slots\":2,\"settings\":{{\"backend\":\"cpu\",\"backend.ctx\":\"512\",\"backend.batch\":\"16\",\"backend.cpu.int8-activations\":\"false\",\"backend.threads\":\"2\",\"engine.speculative\":\"off\",\"backend.kv-paged\":\"true\",\"engine.scheduler\":\"mixed\"}}}}"
    );
    let j = wait_load(&body);
    check(j.get("state").and_then(jllm_base::Value::as_str) == Some("DONE"), &format!("paged real model load job DONE: {j:?}"));
    let loaded = jllm_base::json::parse(&c.get("/api/models/loaded").text()).unwrap();
    let m = &loaded.as_array().unwrap()[0];
    check(
        m.get("id").and_then(jllm_base::Value::as_str) == Some("paged-real")
            && m.get("slots").and_then(jllm_base::Value::as_i64) == Some(2),
        "loaded real paged model reports 2 slots",
    );
    let memory = jllm_base::json::parse(&c.get("/api/memory").text()).unwrap();
    let kv = memory
        .as_array()
        .unwrap()[0]
        .get("report")
        .and_then(|r| r.get("kv"))
        .cloned()
        .unwrap_or(jllm_base::Value::Null);
    check(
        kv.get("mode").and_then(jllm_base::Value::as_str) == Some("paged")
            && kv.get("hot").and_then(|h| h.get("maxBlocks")).and_then(jllm_base::Value::as_i64).unwrap_or(0) > 0,
        &format!("GET /api/memory reports the real paged pool: {}", jllm_base::json::write(&memory)),
    );
    let r1 = complete("paged-real", &format!("{system}Question one?"), 4);
    let j1 = jllm_base::json::parse(&r1.text()).unwrap();
    let r2 = complete("paged-real", &format!("{system}Question two?"), 4);
    let j2 = jllm_base::json::parse(&r2.text()).unwrap();
    let usage2 = j2.get("usage").cloned().unwrap_or(jllm_base::Value::Null);
    let cached = usage2.get("cached_tokens").and_then(jllm_base::Value::as_i64).unwrap_or(-1);
    let prompt2 = usage2.get("prompt_tokens").and_then(jllm_base::Value::as_i64).unwrap_or(0);
    check(
        r1.status == 200 && r2.status == 200 && prompt2 > 80 && cached > prompt2 / 2,
        &format!(
            "the real paged slots served completions and the second reused the shared prompt ({cached} of {prompt2} cached; statuses {} and {})",
            r1.status, r2.status
        ),
    );
    let _ = j1;
    let unload = c.delete("/api/models/loaded?id=paged-real");
    check(unload.status == 200, "unload paged real model -> 200");

    // 2. Sparse decode attention through the loader/console settings.
    let sparse_body = format!(
        "{{\"source\":{src},\"id\":\"sparse-real\",\"settings\":{{\"backend\":\"cpu\",\"backend.ctx\":\"512\",\"backend.batch\":\"16\",\"backend.cpu.int8-activations\":\"false\",\"backend.threads\":\"2\",\"engine.speculative\":\"off\",\"backend.kv-sparse\":\"true\",\"backend.kv-sparse-blocks\":\"1\",\"backend.kv-sparse-sink\":\"16\",\"backend.kv-sparse-window\":\"16\",\"backend.kv-sparse-dense-layers\":\"0\"}}}}"
    );
    let j = wait_load(&sparse_body);
    check(j.get("state").and_then(jllm_base::Value::as_str) == Some("DONE"), &format!("sparse real model load job DONE: {j:?}"));
    let rs = complete("sparse-real", &system, 8);
    check(rs.status == 200 && rs.text().contains("\"choices\""), &format!("sparse completion served: {} {}", rs.status, rs.text()));
    check(c.delete("/api/models/loaded?id=sparse-real").status == 200, "unload sparse real model -> 200");

    // 3. Tiered CPU pool with its SSD block store under the console's temp directory.
    let tier_dir = dir.path().join("tier-store");
    let tier_body = format!(
        "{{\"source\":{src},\"id\":\"tier-real\",\"settings\":{{\"backend\":\"cpu\",\"backend.ctx\":\"512\",\"backend.batch\":\"16\",\"backend.cpu.int8-activations\":\"false\",\"backend.threads\":\"2\",\"engine.speculative\":\"off\",\"backend.kv-tier\":\"true\",\"backend.kv-hot-mb\":\"1\",\"backend.kv-tier-max-gb\":\"1\",\"backend.kv-tier-dir\":{}}}}}",
        jllm_base::json::write(&jllm_base::Value::Str(tier_dir.display().to_string()))
    );
    let j = wait_load(&tier_body);
    check(j.get("state").and_then(jllm_base::Value::as_str) == Some("DONE"), &format!("tier real model load job DONE: {j:?}"));
    let rt = complete("tier-real", &format!("{system}Question three?"), 4);
    check(rt.status == 200 && rt.text().contains("\"choices\""), &format!("tier completion served: {} {}", rt.status, rt.text()));
    let mem = jllm_base::json::parse(&c.get("/api/memory").text()).unwrap();
    check(
        mem.to_string().contains("paged"),
        &format!("tiered real model reports paged KV: {}", jllm_base::json::write(&mem)),
    );
    check(c.delete("/api/models/loaded?id=tier-real").status == 200, "unload tiered real model -> 200");
}

#[test]
fn kv_cache_and_memory_without_models() {
    let c = start();
    let r = c.get("/api/kv-cache");
    let v: jllm_base::Value = jllm_base::json::parse(&r.text()).unwrap();
    check(
        r.status == 200
            && v.get("enabled").and_then(jllm_base::Value::as_bool) == Some(true)
            && v.get("files").and_then(jllm_base::Value::as_i64) == Some(0)
            && v.get("maxBytes").and_then(jllm_base::Value::as_i64) == Some(10_000_000_000)
            && v.get("minTokens").and_then(jllm_base::Value::as_i64) == Some(512)
            && v.get("saveAfterMs").and_then(jllm_base::Value::as_i64) == Some(2000)
            && v.get("dir").and_then(jllm_base::Value::as_str) == Some(c.server.kv_store().dir().display().to_string().as_str()),
        "GET /api/kv-cache with no saved files",
    );
    let saved = c.post_json("/api/kv-cache/save", "{}");
    check(saved.status == 200, "POST /api/kv-cache/save -> 200 even with no models");
    let cleared = c.delete("/api/kv-cache");
    let cv: jllm_base::Value = jllm_base::json::parse(&cleared.text()).unwrap();
    check(cleared.status == 200 && cv.get("deleted").and_then(jllm_base::Value::as_i64) == Some(0), "DELETE /api/kv-cache -> deleted 0");
    let m = c.get("/api/memory");
    check(m.status == 200 && m.text() == "[]", "GET /api/memory with no models is []");
}

#[test]
fn settings_endpoints_round_trip_and_errors() {
    let c = start();
    let r = c.get("/api/settings");
    let arr = jllm_base::json::parse(&r.text()).unwrap();
    let list = arr.as_array().unwrap();
    let ctx = list.iter().find(|x| x.get("key").and_then(jllm_base::Value::as_str) == Some("backend.ctx")).unwrap();
    check(
        r.status == 200 && ctx.get("value").and_then(jllm_base::Value::as_str) == Some("auto") && ctx.get("defaultValue").and_then(jllm_base::Value::as_str) == Some("auto") && ctx.get("source").and_then(jllm_base::Value::as_str) == Some("default") && ctx.get("group").and_then(jllm_base::Value::as_str) == Some("backend") && ctx.get("scope").and_then(jllm_base::Value::as_str) == Some("LOAD") && !ctx.get("help").and_then(jllm_base::Value::as_str).unwrap_or("").is_empty(),
        "GET /api/settings lists backend.ctx with default, group, scope, help",
    );
    let put = c.put_json("/api/settings", "{\"changes\":{\"sampling.temperature\":\"0.3\"}}");
    let stored = std::fs::read_to_string(c.server.settings().file()).unwrap();
    let v = jllm_base::json::parse(&put.text()).unwrap();
    let temp = v.as_array().unwrap().iter().find(|x| x.get("key").and_then(jllm_base::Value::as_str) == Some("sampling.temperature")).unwrap();
    check(
        put.status == 200 && stored.contains("sampling.temperature=0.3") && temp.get("value").and_then(jllm_base::Value::as_str) == Some("0.3") && temp.get("source").and_then(jllm_base::Value::as_str) == Some("web"),
        "PUT /api/settings saves sampling.temperature=0.3 and answers with the views",
    );
    let bad = c.put_json("/api/settings", "{\"changes\":{\"backend.ctx\":\"0\",\"sampling.top-k\":\"5\"}}");
    let stored2 = std::fs::read_to_string(c.server.settings().file()).unwrap();
    check(
        bad.status == 400 && bad.text().contains("backend.ctx") && stored2 == stored && !stored2.contains("sampling.top-k"),
        "invalid settings -> 400 naming the key and nothing stored",
    );
    let unknown = c.put_json("/api/settings", "{\"changes\":{\"no.such.key\":\"1\"}}");
    check(unknown.status == 400 && unknown.text().contains("unknown setting no.such.key"), "unknown key -> 400");
    let reset = c.put_json("/api/settings", "{\"changes\":{},\"reset\":[\"sampling.temperature\"]}");
    let stored3 = std::fs::read_to_string(c.server.settings().file()).unwrap();
    check(reset.status == 200 && !stored3.contains("sampling.temperature"), "reset removes the override from the file");
    let bad_json = req(c.port, "PUT", "/api/settings", Some("{"), &[("Content-Type", "application/json")]);
    check(bad_json.status == 400 && bad_json.text().contains("invalid JSON"), "broken JSON -> 400 invalid JSON");
}

#[test]
fn load_validation_and_jobs() {
    let dir = tempfile::tempdir().unwrap();
    let model_root = dir.path().join("models");
    std::fs::create_dir_all(model_root.join("Qwen_Qwen3-0.6B")).unwrap();
    let settings_file = dir.path().join("jllm-web.properties");
    let init = format!("model.dir={}\n", model_root.display());
    let mut props = base_props(dir.path());
    props.settings_file = settings_file.display().to_string();
    let c = start_with(props, Some(&init));
    let cases: [(&str, &str, &str); 4] = [
        ("{\"source\":\"https://huggingface.co/datasets/a/b\"}", "not a model repository", "datasets link rejected"),
        ("{\"source\":\"Qwen/Qwen3-0.6B\",\"settings\":{\"backend.ctx\":\"-5\"}}", "backend.ctx", "invalid setting rejected"),
        ("{\"source\":\"Qwen/Qwen3-0.6B\",\"settings\":{\"model.repo\":\"x/y\"}}", "given by the source", "model.repo in settings rejected"),
        ("{\"source\":\"Qwen/Qwen3-0.6B\",\"slots\":17}", "slots must be 1 to 16", "slots out of range rejected"),
    ];
    for (body, want, what) in cases {
        let r = c.post_json("/api/models/load", body);
        check(r.status == 400 && r.text().contains(want), what);
    }
    let jobs = c.get("/api/jobs");
    let jv = jllm_base::json::parse(&jobs.text()).unwrap();
    check(jobs.status == 200 && jv.as_array().unwrap().is_empty(), "GET /api/jobs starts empty after rejected requests");
    let clear = c.delete("/api/jobs");
    check(clear.status == 200, "DELETE /api/jobs -> 200");
}

#[test]
fn no_model_loaded_and_explicit_unsupported_stubs() {
    let c = start();
    let models = c.get("/v1/models");
    let mv = jllm_base::json::parse(&models.text()).unwrap();
    check(models.status == 200 && models.text() == "{\"object\":\"list\",\"data\":[]}", "GET /v1/models -> empty list");
    let chat = c.post_json("/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
    let cv = jllm_base::json::parse(&chat.text()).unwrap();
    check(
        chat.status == 404 && cv.get("error").unwrap().get("code").and_then(jllm_base::Value::as_str) == Some("model_not_found"),
        "POST /v1/chat/completions without a model -> 404 model_not_found",
    );
    let ct = req(c.port, "POST", "/v1/chat/completions", Some("{}"), &[("Content-Type", "text/plain")]);
    check(ct.status == 415 && ct.text().contains("Content-Type must be application/json"), "non-JSON content type -> 415");
    let badjson = c.post_json("/v1/completions", "{nope");
    check(badjson.status == 400 && badjson.text().contains("invalid JSON:"), "invalid JSON -> 400");
    let console_chat = c.post_json("/api/chat", "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
    let chv = jllm_base::json::parse(&console_chat.text()).unwrap();
    check(console_chat.status == 404 && chv.get("error").unwrap().get("code").and_then(jllm_base::Value::as_str) == Some("model_not_found"), "POST /api/chat without a model -> 404");
    let integ = c.get("/api/integrations/opencode");
    check(integ.status == 409 && integ.text().contains("no model is loaded"), "integrations need a loaded model -> 409");
    let tools = c.get("/api/tools");
    check(tools.status == 200 && tools.text().contains("\"name\":\"web_search\"") && tools.text().contains("\"file\":"), "GET /api/tools lists the built-in tools (W4)");
    let mcp = c.post_json("/api/tools/mcp", "{}");
    check(mcp.status == 400 && mcp.text().contains("no servers given"), "POST /api/tools/mcp {} -> 400 no servers given");
    let audio = c.get("/api/audio/models");
    check(audio.status == 200 && audio.text() == "[]", "GET /api/audio/models -> 200 empty list");
    let img = c.post_json("/v1/images/generations", "{}");
    check(img.status == 404 && img.text().contains("model_not_found"), "POST /v1/images/generations without a model -> 404 model_not_found");
    let logs = c.get("/api/logs?after=0");
    let lv = jllm_base::json::parse(&logs.text()).unwrap();
    check(
        logs.status == 200 && lv.get("lines").unwrap().as_array().is_some() && lv.get("pending").is_some() && lv.get("last").and_then(jllm_base::Value::as_i64).is_some(),
        "GET /api/logs returns lines, pending and last",
    );
    let badlogs = c.get("/api/logs?after=x");
    check(badlogs.status == 400 && badlogs.text().contains("after must be an integer"), "GET /api/logs?after=x -> 400");
    let _ = mv;
    let _ = c.dir;
}

#[test]
fn local_models_listing_and_deletion() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("models");
    let mak = root.join("org_repo");
    std::fs::create_dir_all(&mak).unwrap();
    std::fs::write(mak.join("config.json"), "{}").unwrap();
    std::fs::write(mak.join("jllm-q4_0.bin"), [0u8; 7]).unwrap();
    std::fs::write(mak.join("model.gguf"), b"gguf-bytes").unwrap();
    std::fs::write(mak.join("mmproj-F16.gguf"), b"p").unwrap();
    std::fs::write(mak.join(".jllm-web.json"), "{\"repo\":\"org/repo\",\"revision\":\"main\"}").unwrap();
    std::fs::write(root.join("tiny-Q8_0.gguf"), b"abc").unwrap();
    std::fs::write(root.join("big-00001-of-00002.gguf"), b"1234").unwrap();
    std::fs::write(root.join("big-00002-of-00002.gguf"), b"56789").unwrap();
    let diff = root.join("sd");
    std::fs::create_dir_all(&diff).unwrap();
    std::fs::write(diff.join("model_index.json"), "{}").unwrap();
    let init = format!("model.dir={}\n", root.display());
    let mut props = base_props(dir.path());
    props.settings_file = dir.path().join("jllm-web.properties").display().to_string();
    let c = start_with(props, Some(&init));
    let r = c.get("/api/models/local");
    let arr = jllm_base::json::parse(&r.text()).unwrap();
    let list = arr.as_array().unwrap();
    let find = |name: &str| list.iter().find(|m| m.get("name").and_then(jllm_base::Value::as_str) == Some(name)).unwrap();
    check(r.status == 200 && !list.is_empty(), "GET /api/models/local lists models");
    let tiny = find("tiny-Q8_0.gguf");
    check(tiny.get("format").and_then(jllm_base::Value::as_str) == Some("gguf") && tiny.get("bytes").and_then(jllm_base::Value::as_i64) == Some(3), "a GGUF file at the root is listed");
    let big = find("big-00001-of-00002.gguf");
    check(big.get("bytes").and_then(jllm_base::Value::as_i64) == Some(4) && list.iter().all(|m| m.get("name").and_then(jllm_base::Value::as_str) != Some("big-00002-of-00002.gguf")), "a split GGUF counts once (a root file's size is the first part's)");
    let repo = find("org/repo");
    check(
        repo.get("format").and_then(jllm_base::Value::as_str) == Some("safetensors") && repo.get("source").and_then(jllm_base::Value::as_str) == Some("org/repo") && repo.get("revision").and_then(jllm_base::Value::as_str) == Some("main") && repo.get("caches").unwrap().as_array().unwrap().iter().any(|v| v.as_str() == Some("jllm-q4_0.bin")),
        "a safetensors folder uses the .jllm-web.json repo and lists jllm-*.bin caches",
    );
    let gguf_inside = find("org/repo / model.gguf");
    check(
        gguf_inside.get("source").and_then(jllm_base::Value::as_str) == Some("org/repo") && gguf_inside.get("ggufFile").and_then(jllm_base::Value::as_str) == Some("model.gguf") && gguf_inside.get("mmprojs").unwrap().as_array().unwrap().iter().any(|v| v.as_str() == Some("mmproj-F16.gguf")),
        "a GGUF inside a repository folder lists its projector",
    );
    let sd = find("sd");
    check(sd.get("format").and_then(jllm_base::Value::as_str) == Some("diffusers"), "a folder with model_index.json is listed as diffusers");

    let del = c.delete(&format!("/api/models/local?path={}", root.join("tiny-Q8_0.gguf").display()));
    check(del.status == 200 && !root.join("tiny-Q8_0.gguf").exists(), "DELETE /api/models/local removes a GGUF file");
    let del_split = c.delete(&format!("/api/models/local?path={}", root.join("big-00001-of-00002.gguf").display()));
    check(del_split.status == 200 && !root.join("big-00001-of-00002.gguf").exists() && !root.join("big-00002-of-00002.gguf").exists(), "deleting a split GGUF removes all parts");
    let outside = c.delete("/api/models/local?path=/etc/hosts");
    check(outside.status == 400 && outside.text().contains("only models inside"), "deleting outside the model folders -> 400");
    let missing = c.delete(&format!("/api/models/local?path={}", root.join("gone.gguf").display()));
    check(missing.status == 404 && missing.text().contains("no model at"), "deleting a missing file -> 404");
    let deldir = c.delete(&format!("/api/models/local?path={}", mak.display()));
    check(deldir.status == 200 && !mak.exists(), "deleting a directory removes the model folder");
}

#[test]
fn tiny_local_gguf_load_list_memory_unload() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/golden/gguf-families/llama.gguf");
    if !fixture.is_file() {
        eprintln!("SKIPPED: {} is absent", fixture.display());
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let mut props = base_props(dir.path());
    props.settings_file = dir.path().join("jllm-web.properties").display().to_string();
    let c = start_with(props, None);
    let src = std::fs::canonicalize(&fixture).unwrap();
    let body = format!(
        "{{\"source\":{},\"id\":\"tiny\",\"settings\":{{\"backend\":\"cpu\",\"backend.ctx\":\"64\",\"backend.batch\":\"8\",\"backend.kv-paged\":\"false\",\"engine.speculative\":\"off\"}}}}",
        jllm_base::json::write(&jllm_base::Value::Str(src.display().to_string()))
    );
    let r = c.post_json("/api/models/load", &body);
    let job = jllm_base::json::parse(&r.text()).unwrap();
    check(r.status == 200 && job.get("kind").and_then(jllm_base::Value::as_str) == Some("LOAD"), "POST /api/models/load -> LOAD job");
    let deadline = std::time::Instant::now() + Duration::from_secs(60);
    let state = loop {
        let jv = jllm_base::json::parse(&c.get("/api/jobs").text()).unwrap();
        let j = jv.as_array().unwrap()[0].clone();
        let state = j.get("state").and_then(jllm_base::Value::as_str).unwrap_or("").to_string();
        if state == "DONE" || state == "FAILED" || state == "CANCELLED" {
            break (state, j);
        }
        if std::time::Instant::now() > deadline {
            break ("TIMEOUT".to_string(), j);
        }
        thread::sleep(Duration::from_millis(50));
    };
    check(state.0 == "DONE", &format!("tiny GGUF load job finished DONE (got {}, error {:?})", state.0, state.1.get("error")));
    if state.0 != "DONE" {
        return;
    }
    let loaded = jllm_base::json::parse(&c.get("/api/models/loaded").text()).unwrap();
    let m = &loaded.as_array().unwrap()[0];
    check(
        m.get("id").and_then(jllm_base::Value::as_str) == Some("tiny") && m.get("kind").and_then(jllm_base::Value::as_str) == Some("text") && m.get("contextLength").and_then(jllm_base::Value::as_i64) == Some(64) && m.get("slots").and_then(jllm_base::Value::as_i64) == Some(1),
        "GET /api/models/loaded shows tiny with contextLength 64 and 1 slot",
    );
    let v1 = jllm_base::json::parse(&c.get("/v1/models").text()).unwrap();
    let model = &v1.get("data").unwrap().as_array().unwrap()[0];
    check(
        model.get("id").and_then(jllm_base::Value::as_str) == Some("tiny") && model.get("object").and_then(jllm_base::Value::as_str) == Some("model") && model.get("owned_by").and_then(jllm_base::Value::as_str) == Some("jllm-serve") && model.get("kind").and_then(jllm_base::Value::as_str) == Some("text") && model.get("contextLength").and_then(jllm_base::Value::as_i64) == Some(64),
        "GET /v1/models lists tiny with the Java model object fields",
    );
    check(c.get("/v1/models/tiny").status == 200, "GET /v1/models/tiny -> 200");
    let nf = c.get("/v1/models/other");
    check(nf.status == 404 && nf.text().contains("model 'other' is not loaded"), "GET /v1/models/other -> 404");
    let mem = jllm_base::json::parse(&c.get("/api/memory").text()).unwrap();
    check(mem.as_array().unwrap().len() == 1 && mem.as_array().unwrap()[0].get("model").and_then(jllm_base::Value::as_str) == Some("tiny"), "GET /api/memory reports the loaded model");
    let dup = c.post_json("/api/models/load", &body);
    check(dup.status == 409 && dup.text().contains("already loaded"), "loading the same id again -> 409");
    let comp = c.post_json(
        "/v1/completions",
        "{\"model\":\"tiny\",\"prompt\":\"hi\",\"max_tokens\":1,\"temperature\":0}",
    );
    check(
        comp.status == 200 && !comp.text().contains("WP W3") && comp.text().contains("\"choices\""),
        &format!("completions on a loaded model is served by the W3 OpenAI controller: {} {}", comp.status, comp.text()),
    );
    // the tiny llama fixture renders a ~218-token chat prompt, more than its 64-token test context: the real chat
    // path reports context_length_exceeded instead of the old W3 stub
    let cchat = c.post_json(
        "/api/chat",
        "{\"model\":\"tiny\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1,\"temperature\":0}",
    );
    check(
        cchat.status == 200
            && !cchat.text().contains("WP W3")
            && cchat.text().contains("\"type\":\"error\"")
            && cchat.text().contains("prompt has 218 tokens, context is 64")
            && cchat.text().contains("\"type\":\"done\""),
        &format!("console chat on a loaded model streams the W3 start/error/done events: {} {}", cchat.status, cchat.text()),
    );
    let del = c.delete("/api/models/loaded?id=tiny");
    check(del.status == 200 && del.text() == "{\"unloaded\":\"tiny\"}", "DELETE /api/models/loaded?id=tiny -> unloaded");
    let after = jllm_base::json::parse(&c.get("/api/models/loaded").text()).unwrap();
    check(after.as_array().unwrap().is_empty(), "the unloaded model is gone");
    let del2 = c.delete("/api/models/loaded?id=tiny");
    check(del2.status == 404 && del2.text().contains("model 'tiny' is not loaded"), "unloading an unknown model -> 404");
}
