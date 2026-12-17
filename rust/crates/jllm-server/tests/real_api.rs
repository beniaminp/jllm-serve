//! Real-backend HTTP checks for C5/E3: `ServerSlotsTest` through `ApiServer::on_slots` on the committed tiny llama
//! GGUF with the real CPU backend, a shared paged `KvPool`, three `BatchGroup` slots and mixed passes. The Java test
//! uses `models/Qwen_Qwen3-0.6B` (weights absent in this cache); the same requests/assertions run here on the fixture.

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use jllm_base::settings::BUNDLED;
use jllm_base::Settings;
use jllm_engine::engine::SlotPool;
use jllm_engine::loader::ModelLoader;
use jllm_engine::settings::SettingsExt;
use jllm_model::hub::HuggingFaceHub;
use jllm_server::api::{ApiServer, Options as ApiOptions};
use jllm_server::Options as HttpOptions;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

fn settings(args: &[&str]) -> Settings {
    let mut all = vec!["run"];
    all.extend_from_slice(args);
    Settings::load_from(BUNDLED, &all, None, Path::new("/nonexistent/jllm.properties")).expect("settings")
}

#[derive(Debug)]
struct Resp {
    status: u16,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

impl Resp {
    fn header(&self, k: &str) -> &str {
        self.headers.get(k).map(String::as_str).unwrap_or("")
    }
}

impl Resp {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

fn read_line(s: &mut TcpStream) -> io::Result<Option<String>> {
    let mut v = Vec::new();
    let mut b = [0u8; 1];
    loop {
        match s.read(&mut b)? {
            0 => return Ok(if v.is_empty() { None } else { Some(String::from_utf8_lossy(&v).into_owned()) }),
            _ => {
                if b[0] == b'\n' {
                    if v.last() == Some(&b'\r') {
                        v.pop();
                    }
                    return Ok(Some(String::from_utf8_lossy(&v).into_owned()));
                }
                v.push(b[0]);
            }
        }
    }
}

fn read_response(s: &mut TcpStream) -> io::Result<Resp> {
    let status = read_line(s)?.ok_or_else(|| io::Error::other("closed"))?;
    let status: u16 = status.split(' ').nth(1).unwrap_or("0").parse().unwrap_or(0);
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
            let len = read_line(s)?.unwrap_or_default();
            let n = usize::from_str_radix(len.trim(), 16).unwrap_or(0);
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
        s.read_exact(&mut body)?;
    }
    Ok(Resp { status, headers, body })
}

fn request(port: u16, method: &str, path: &str, body: Option<&str>) -> Resp {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
    let b = body.map(str::as_bytes).unwrap_or(&[]);
    let mut raw = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    if body.is_some() {
        raw.push_str("Content-Type: application/json\r\n");
        raw.push_str(&format!("Content-Length: {}\r\n", b.len()));
    }
    raw.push_str("\r\n");
    let mut bytes = raw.into_bytes();
    bytes.extend_from_slice(b);
    s.write_all(&bytes).unwrap();
    s.flush().unwrap();
    read_response(&mut s).unwrap()
}

fn completion(port: u16, prompt: &str, max_tokens: i64) -> Resp {
    let body = format!(
        "{{\"model\":\"tiny\",\"prompt\":{},\"max_tokens\":{max_tokens},\"temperature\":0}}",
        jllm_base::json::write(&jllm_base::Value::Str(prompt.to_string()))
    );
    request(port, "POST", "/v1/completions", Some(&body))
}

fn text_of(r: &Resp) -> String {
    jllm_base::json::parse(&r.text()).unwrap().get("choices").unwrap().as_array().unwrap()[0]
        .get("text")
        .and_then(jllm_base::Value::as_str)
        .unwrap_or("")
        .to_string()
}

#[test]
fn server_slots_api_on_real_cpu_paged_mixed_model() {
    let fixture = fixtures().join("golden/gguf-families/llama.gguf");
    if !fixture.is_file() {
        eprintln!("SKIPPED: {} is absent", fixture.display());
        return;
    }
    let st = settings(&[
        "--backend",
        "cpu",
        "--backend.ctx",
        "512",
        "--backend.batch",
        "64",
        "--backend.cpu.int8-activations",
        "false",
        "--backend.threads",
        "2",
        "--engine.speculative",
        "off",
        "--backend.kv-paged",
        "true",
        "--engine.scheduler",
        "mixed",
    ]);
    let hub = HuggingFaceHub::with(Some("http://127.0.0.1:9"), None, 100).unwrap();
    let path = fixture.to_str().unwrap();
    let loaded = ModelLoader::load_slots(&st, &hub, path, 3).unwrap_or_else(|e| panic!("real load: {e}"));
    let engines = vec![
        loaded.engine_arc(),
        Arc::new(ModelLoader::extra_engine(&st, &loaded).unwrap()),
        Arc::new(ModelLoader::extra_engine(&st, &loaded).unwrap()),
    ];
    assert!(engines[0].is_paged(), "real model pages its KV");
    assert!(engines[0].batch_group().is_some_and(|g| g.mixed()), "real model mixed passes");
    let mixed = if ModelLoader::mixed_wanted(&st, &loaded.weights().arch).unwrap() {
        Some(jllm_engine::engine::admission::Config {
            max_running: st.get_int("engine.max-running").unwrap().max(0) as usize,
            preempt: st.get_bool("engine.preempt").unwrap(),
            session_max: st.get_int("engine.session-max-running").unwrap().max(0) as usize,
            age_promote: st.get_long("engine.age-promote-ms").unwrap().max(0).saturating_mul(1_000_000),
        })
    } else {
        None
    };
    let pool = Arc::new(SlotPool::new(engines.clone(), mixed, None, "tiny-real").unwrap());
    let http = HttpOptions::new(1000, 1000, 16, 64 * 1024, None).unwrap();
    let api = Arc::new(
        ApiServer::on_slots(
            Some(pool.clone()),
            "tiny",
            "127.0.0.1",
            0,
            ApiOptions {
                sampling: st.sampling().unwrap(),
                thinking_default: false,
                max_prompt_bytes: 0,
                request_timeout_ms: 0,
                http,
            },
        )
        .unwrap(),
    );
    let port = api.port();
    let server = api.clone();
    thread::spawn(move || server.serve());
    let health: jllm_base::Value = jllm_base::json::parse(&request(port, "GET", "/health", None).text()).unwrap();
    assert_eq!(health.get("slots").and_then(jllm_base::Value::as_i64), Some(3));
    assert_eq!(health.get("busy_slots").and_then(jllm_base::Value::as_i64), Some(0));

    let system = std::iter::repeat_n("Item is a small wooden box that holds brass keys. ", 10).collect::<String>();
    let r1 = completion(port, &format!("{system}Question one?"), 4);
    assert_eq!(r1.status, 200, "{}", r1.text());
    assert!(r1.header("content-type").starts_with("application/json"), "content type: {}", r1.header("content-type"));
    let r2 = completion(port, &format!("{system}Question two?"), 4);
    assert_eq!(r2.status, 200, "{}", r2.text());
    let j2 = jllm_base::json::parse(&r2.text()).unwrap();
    let usage2 = j2.get("usage").cloned().unwrap_or(jllm_base::Value::Null);
    let cached = usage2.get("cached_tokens").and_then(jllm_base::Value::as_i64).unwrap_or(-1);
    let prompt2 = usage2.get("prompt_tokens").and_then(jllm_base::Value::as_i64).unwrap_or(0);
    assert!(
        prompt2 > 80 && cached > prompt2 / 2,
        "the real API's second request reused the shared prompt ({cached} of {prompt2} cached): {} / {}",
        r1.text(),
        r2.text()
    );
    // three concurrent requests answer like the sequential baseline
    let baseline: Vec<String> = (0..3)
        .map(|i| text_of(&completion(port, &format!("{system}Concurrent question {i}?"), 8)))
        .collect();
    let mut threads = Vec::new();
    for i in 0..3 {
        let p = format!("{system}Concurrent question {i}?");
        threads.push(thread::spawn(move || {
            let r = completion(port, &p, 8);
            (r.status, text_of(&r))
        }));
    }
    for (i, t) in threads.into_iter().enumerate() {
        let (status, text_out) = t.join().unwrap();
        assert_eq!(status, 200);
        assert_eq!(text_out, baseline[i], "concurrent request {i} answers like the sequential baseline");
    }
    let stats = pool.first().kv_pool().unwrap().stats();
    assert!(stats.cached_blocks > 0 && stats.used_blocks <= stats.max_blocks, "paged KV used within budget: {stats:?}");
    api.close();
    pool.stop();
    drop(engines);
    drop(loaded);
}
