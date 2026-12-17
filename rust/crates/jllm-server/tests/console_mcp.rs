//! W5 console tests: the MCP transports against local stub servers (stdio child process, Streamable HTTP, legacy
//! SSE), the manager routes `/api/tools/mcp*` and live servers in `/api/tools`, and MCP tools in `/api/chat`.

mod chat_common;
use chat_common::*;

use indexmap::IndexMap;
use jllm_base::{json, Value};
use jllm_server::console::mcp::{
    content_text, McpManager, State as McpState, PROTOCOL_VERSION,
};
use jllm_server::console::mcp_http::HttpTransport;
use jllm_server::console::mcp_sse::SseTransport;
use jllm_server::console::mcp_stdio::StdioTransport;
use jllm_server::console::mcp_transport::{McpError, McpTransport};
use jllm_server::console::tools::ToolsConfig;
use jllm_server::{ConsoleServer, Options, WebProperties};
use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const T: Duration = Duration::from_secs(60);

fn fake_server_binary() -> Option<String> {
    let p = env!("CARGO_BIN_EXE_fake_mcp_server");
    if Path::new(p).is_file() {
        Some(p.to_string())
    } else {
        eprintln!("SKIPPED: fake_mcp_server binary {p} is absent");
        None
    }
}

fn call_tool(server: &TestServer, name: &str, args: Value) -> (u16, Value) {
    let body = json::write(&Value::obj([("name", Value::Str(name.into())), ("arguments", args)]));
    let r = server.post_json("/api/tools/call", &body);
    (r.status, r.json())
}

// ------------------------------------------------------------------ Stub HTTP server for Streamable HTTP

struct HttpReq {
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

struct HttpResp {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl HttpResp {
    fn empty(status: u16) -> HttpResp {
        HttpResp { status, headers: Vec::new(), body: Vec::new() }
    }
    fn json(body: String) -> HttpResp {
        HttpResp {
            status: 200,
            headers: vec![("Content-Type".into(), "application/json".into())],
            body: body.into_bytes(),
        }
    }
}

struct StubServer {
    port: u16,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl StubServer {
    fn start<F>(handler: F) -> StubServer
    where
        F: Fn(HttpReq) -> HttpResp + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let handler = Arc::new(handler);
        let handle = thread::spawn(move || {
            while !stop2.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let h = handler.clone();
                        thread::spawn(move || {
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
                            if let Ok(req) = read_request(&mut stream) {
                                let resp = h(req);
                                let _ = write_response(&mut stream, &resp);
                            }
                        });
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5))
                    }
                    Err(_) => break,
                }
            }
        });
        StubServer { port, stop, handle: Some(handle) }
    }

    fn url(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{}", self.port, path)
    }
}

impl Drop for StubServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(("127.0.0.1", self.port));
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn read_request(stream: &mut TcpStream) -> io::Result<HttpReq> {
    let mut data = Vec::new();
    let mut b = [0u8; 1];
    loop {
        let n = stream.read(&mut b)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "closed before headers"));
        }
        data.push(b[0]);
        if data.ends_with(b"\r\n\r\n") {
            break;
        }
    }
    let head = String::from_utf8_lossy(&data[..data.len() - 4]).into_owned();
    let mut lines = head.split("\r\n");
    let first = lines.next().unwrap_or("");
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();
    let mut headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    let len = headers
        .get("content-length")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    let mut body = vec![0u8; len];
    if len > 0 {
        stream.read_exact(&mut body)?;
    }
    Ok(HttpReq { method, path, headers, body })
}

fn write_response(stream: &mut TcpStream, resp: &HttpResp) -> io::Result<()> {
    let reason = match resp.status {
        200 => "OK",
        202 => "Accepted",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        500 => "Internal Server Error",
        _ => "OK",
    };
    let mut raw = format!("HTTP/1.1 {} {reason}\r\n", resp.status);
    let has_ct = resp
        .headers
        .iter()
        .any(|(k, _)| k.eq_ignore_ascii_case("content-type"));
    if !has_ct && !resp.body.is_empty() {
        raw.push_str("Content-Type: application/json\r\n");
    }
    for (k, v) in &resp.headers {
        raw.push_str(&format!("{k}: {v}\r\n"));
    }
    raw.push_str(&format!("Content-Length: {}\r\n", resp.body.len()));
    raw.push_str("Connection: close\r\n\r\n");
    stream.write_all(raw.as_bytes())?;
    stream.write_all(&resp.body)?;
    stream.flush()
}

#[derive(Default)]
struct HttpStubState {
    seen_session: Mutex<Option<String>>,
    seen_protocol: Mutex<Option<String>>,
    seen_auth: Mutex<Option<String>>,
    saw_delete: AtomicBool,
    delete_session: Mutex<Option<String>>,
}

fn http_mcp_stub() -> (StubServer, Arc<HttpStubState>) {
    let state = Arc::new(HttpStubState::default());
    let s2 = state.clone();
    let server = StubServer::start(move |req| {
        if req.method == "DELETE" {
            s2.saw_delete.store(true, Ordering::SeqCst);
            *s2.delete_session.lock().unwrap() = req.headers.get("mcp-session-id").cloned();
            *s2.seen_auth.lock().unwrap() = req.headers.get("authorization").cloned();
            return HttpResp::empty(200);
        }
        let msg = json::parse(&String::from_utf8_lossy(&req.body)).unwrap();
        let method = msg.str("method", "").to_string();
        let id = msg.get("id").filter(|v| !v.is_null()).cloned();
        *s2.seen_auth.lock().unwrap() = req.headers.get("authorization").cloned();
        if let Some(s) = req.headers.get("mcp-session-id") {
            *s2.seen_session.lock().unwrap() = Some(s.clone());
        }
        if let Some(p) = req.headers.get("mcp-protocol-version") {
            *s2.seen_protocol.lock().unwrap() = Some(p.clone());
        }
        if method == "initialize" {
            *s2.seen_session.lock().unwrap() = None;
        }
        let Some(id) = id else {
            return HttpResp::empty(202);
        };
        let result = match method.as_str() {
            "initialize" => Value::obj([
                ("protocolVersion", Value::Str("2025-06-18".into())),
                (
                    "serverInfo",
                    Value::obj([
                        ("name", Value::Str("web".into())),
                        ("version", Value::Str("1".into())),
                    ]),
                ),
            ]),
            "tools/list" => Value::obj([(
                "tools",
                Value::Array(vec![Value::obj([
                    ("name", Value::Str("add".into())),
                    ("inputSchema", Value::obj([("type", Value::Str("object".into()))])),
                ])]),
            )]),
            _ => Value::obj([(
                "content",
                Value::Array(vec![Value::obj([
                    ("type", Value::Str("text".into())),
                    ("text", Value::Str("3".into())),
                ])]),
            )]),
        };
        let answer = json::write(&Value::obj([
            ("jsonrpc", Value::Str("2.0".into())),
            ("id", id),
            ("result", result),
        ]));
        if method == "initialize" {
            let mut resp = HttpResp::json(answer);
            resp.headers.push(("Mcp-Session-Id".into(), "s-42".into()));
            resp
        } else if method == "tools/call" {
            HttpResp {
                status: 200,
                headers: vec![("Content-Type".into(), "text/event-stream".into())],
                body: format!(
                    "event: message\ndata: {{\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\"}}\n\ndata: {answer}\n\n"
                )
                .into_bytes(),
            }
        } else {
            HttpResp::json(answer)
        }
    });
    (server, state)
}

#[test]
fn http_transport_matches_java_mcp_transport_test() {
    let (server, state) = http_mcp_stub();
    let t = HttpTransport::new(server.url("/mcp"), IndexMap::new());
    t.request("initialize", Some(Value::obj(std::iter::empty::<(&str, Value)>())), T).unwrap();
    t.notify("notifications/initialized", None).unwrap();
    assert_eq!(state.seen_session.lock().unwrap().clone(), Some("s-42".to_string()));
    let list = t.request("tools/list", Some(Value::obj(std::iter::empty::<(&str, Value)>())), T).unwrap();
    assert_eq!(list.get("tools").unwrap().as_array().unwrap().len(), 1);
    let call = t
        .request(
            "tools/call",
            Some(Value::obj([("name", Value::Str("add".into()))])),
            T,
        )
        .unwrap();
    assert_eq!(content_text(&Value::Object(call)), "3");
    t.close();
    assert!(t.is_closed());
}

// ------------------------------------------------------------------ Stub legacy SSE server

fn write_chunk(stream: &mut TcpStream, text: &str) -> io::Result<()> {
    let bytes = text.as_bytes();
    write!(stream, "{:x}\r\n", bytes.len())?;
    stream.write_all(bytes)?;
    stream.write_all(b"\r\n")?;
    stream.flush()
}

struct SseStub {
    port: u16,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
    seen_path: Arc<Mutex<Option<String>>>,
    seen_header: Arc<Mutex<Option<String>>>,
}

impl SseStub {
    fn start() -> SseStub {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let seen_path = Arc::new(Mutex::new(None));
        let seen_header = Arc::new(Mutex::new(None));
        let (tx, rx) = mpsc::channel::<Value>();
        let tx = Arc::new(Mutex::new(tx));
        let rx = Arc::new(Mutex::new(Some(rx)));
        let sp2 = seen_path.clone();
        let sh2 = seen_header.clone();
        let handle = thread::spawn(move || {
            while !stop2.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let tx = tx.clone();
                        let rx = rx.clone();
                        let seen_path = sp2.clone();
                        let seen_header = sh2.clone();
                        let stop = stop2.clone();
                        thread::spawn(move || {
                            let Ok(req) = read_request(&mut stream) else { return };
                            if req.method == "GET" && req.path == "/sse" {
                                let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                                if stream.write_all(head.as_bytes()).is_err() {
                                    return;
                                }
                                if write_chunk(
                                    &mut stream,
                                    "event: endpoint\ndata: /messages?sessionId=abc\n\n",
                                )
                                .is_err()
                                {
                                    return;
                                }
                                let rx = rx.lock().unwrap().take();
                                let Some(rx) = rx else { return };
                                while !stop.load(Ordering::SeqCst) {
                                    match rx.recv_timeout(Duration::from_millis(50)) {
                                        Ok(resp) => {
                                            let frame = format!("data: {}\n\n", json::write(&resp));
                                            if write_chunk(&mut stream, &frame).is_err() {
                                                break;
                                            }
                                        }
                                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                                    }
                                }
                                return;
                            }
                            if req.method == "POST" && req.path.starts_with("/messages") {
                                *seen_path.lock().unwrap() = Some(req.path.clone());
                                *seen_header.lock().unwrap() =
                                    req.headers.get("x-test").cloned();
                                let msg = json::parse(&String::from_utf8_lossy(&req.body)).unwrap();
                                let method = msg.str("method", "").to_string();
                                if let Some(id) = msg.get("id").filter(|v| !v.is_null()).cloned() {
                                    let result = match method.as_str() {
                                        "initialize" => Value::obj([
                                            ("protocolVersion", Value::Str("2025-06-18".into())),
                                            (
                                                "serverInfo",
                                                Value::obj([
                                                    ("name", Value::Str("sse".into())),
                                                    ("version", Value::Str("2".into())),
                                                ]),
                                            ),
                                        ]),
                                        "tools/list" => Value::obj([(
                                            "tools",
                                            Value::Array(vec![Value::obj([
                                                ("name", Value::Str("echo".into())),
                                                (
                                                    "inputSchema",
                                                    Value::obj([(
                                                        "type",
                                                        Value::Str("object".into()),
                                                    )]),
                                                ),
                                            ])]),
                                        )]),
                                        _ => Value::obj([(
                                            "content",
                                            Value::Array(vec![Value::obj([
                                                ("type", Value::Str("text".into())),
                                                ("text", Value::Str("over sse".into())),
                                            ])]),
                                        )]),
                                    };
                                    let resp = Value::obj([
                                        ("jsonrpc", Value::Str("2.0".into())),
                                        ("id", id),
                                        ("result", result),
                                    ]);
                                    let _ = tx.lock().unwrap().send(resp);
                                }
                                let resp = HttpResp::empty(202);
                                let _ = write_response(&mut stream, &resp);
                            }
                        });
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5))
                    }
                    Err(_) => break,
                }
            }
        });
        SseStub {
            port,
            stop,
            handle: Some(handle),
            seen_path,
            seen_header,
        }
    }

    fn url(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{}", self.port, path)
    }
}

impl Drop for SseStub {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(("127.0.0.1", self.port));
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[test]
fn sse_transport_matches_java_legacy_sse() {
    let stub = SseStub::start();
    let mut headers = IndexMap::new();
    headers.insert("X-Test".to_string(), "yes".to_string());
    let t = SseTransport::new(stub.url("/sse"), headers).unwrap();
    let init = t
        .request("initialize", Some(Value::obj(std::iter::empty::<(&str, Value)>())), T)
        .unwrap();
    assert_eq!(
        init.get("serverInfo").unwrap().str("name", ""),
        "sse"
    );
    t.notify("notifications/initialized", None).unwrap();
    let list = t
        .request("tools/list", Some(Value::obj(std::iter::empty::<(&str, Value)>())), T)
        .unwrap();
    assert_eq!(list.get("tools").unwrap().as_array().unwrap().len(), 1);
    let call = t
        .request(
            "tools/call",
            Some(Value::obj([("name", Value::Str("echo".into()))])),
            T,
        )
        .unwrap();
    assert_eq!(content_text(&Value::Object(call)), "over sse");
    assert_eq!(
        stub.seen_path.lock().unwrap().clone(),
        Some("/messages?sessionId=abc".to_string())
    );
    assert_eq!(stub.seen_header.lock().unwrap().clone(), Some("yes".to_string()));
    t.close();
}

// ------------------------------------------------------------------ Java McpTransportTest.studio

#[test]
fn stdio_transport_matches_java_mcp_transport_test() {
    let Some(bin) = fake_server_binary() else { return };
    let t = StdioTransport::new(
        "fake",
        &bin,
        Vec::new(),
        IndexMap::new(),
        None,
    )
    .unwrap();
    let init = t
        .request(
            "initialize",
            Some(Value::obj([(
                "protocolVersion",
                Value::Str(PROTOCOL_VERSION.into()),
            )])),
            T,
        )
        .unwrap();
    assert_eq!(init.get("serverInfo").unwrap().str("name", ""), "fake");
    t.notify("notifications/initialized", None).unwrap();
    let list = t
        .request("tools/list", Some(Value::obj(std::iter::empty::<(&str, Value)>())), T)
        .unwrap();
    let tools = list.get("tools").unwrap().as_array().unwrap();
    assert_eq!(tools.len(), 2);
    let r = t
        .request(
            "tools/call",
            Some(Value::obj([
                ("name", Value::Str("echo".into())),
                ("arguments", Value::obj([("text", Value::Str("hi".into()))])),
            ])),
            T,
        )
        .unwrap();
    assert_eq!(content_text(&Value::Object(r)), "echo: hi");
    let f = t
        .request(
            "tools/call",
            Some(Value::obj([
                ("name", Value::Str("fail".into())),
                ("arguments", Value::obj(std::iter::empty::<(&str, Value)>())),
            ])),
            T,
        )
        .unwrap();
    assert!(f.get("isError").and_then(Value::as_bool).unwrap_or(false));
    let err = t.request("nope", None, T).unwrap_err();
    assert!(matches!(err, McpError::Rpc { code: -32601, .. }), "{err:?}");
    assert_eq!(err.message(), "no nope");
    t.close();
}

// ------------------------------------------------------------------ manager routes and lifecycle

#[test]
fn mcp_routes_match_java_web_api_test_and_lifecycle() {
    let Some(bin) = fake_server_binary() else { return };
    let server = TestServer::start(None);

    // validation and admin errors
    let r = server.post_json("/api/tools/mcp", "{}");
    assert_eq!(r.status, 400, "{}", r.text());
    assert_eq!(r.json().str("error", ""), "no servers given");
    let r = server.post_json("/api/tools/mcp", "{\"mcpServers\":{\"bad name\":{\"command\":\"x\"}}}");
    assert_eq!(r.status, 400, "{}", r.text());
    assert_eq!(
        r.json().str("error", ""),
        "server names are 1 to 32 letters, digits, '_' or '-'"
    );
    let r = server.post_json("/api/tools/mcp", "{\"x\":3}");
    assert_eq!(r.status, 400);
    assert!(r.text().contains("x: the entry must be an object"), "{}", r.text());

    // a server whose command does not exist is stored, and reported as failed (Java WebApiTest)
    let r = server.post_json(
        "/api/tools/mcp",
        "{\"mcpServers\":{\"ghost\":{\"command\":\"/no/such/mcp-server\"}}}",
    );
    assert_eq!(r.status, 200, "{}", r.text());
    let v = r.json();
    let views = v.as_array().unwrap();
    assert_eq!(views.len(), 1);
    assert_eq!(views[0].str("state", ""), "FAILED");
    assert!(views[0].str("error", "").contains("cannot start '/no/such/mcp-server'"), "{}", r.text());
    let r = server.get("/api/tools");
    let ov = r.json();
    let servers = ov.list("servers").unwrap();
    assert_eq!(servers.len(), 1);
    assert_eq!(servers[0].str("name", ""), "ghost");
    assert_eq!(servers[0].str("type", ""), "stdio");
    assert_eq!(servers[0].str("state", ""), "FAILED");
    assert_eq!(servers[0].get("connectedAt").and_then(Value::as_i64), Some(0));
    let r = server.request("DELETE", "/api/tools/mcp/ghost", None, &[]);
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.json().str("removed", ""), "ghost");
    let r = server.request("DELETE", "/api/tools/mcp/ghost", None, &[]);
    assert_eq!(r.status, 404, "{}", r.text());
    assert_eq!(r.json().str("error", ""), "no MCP server ghost");
    let r = server.post_json("/api/tools/mcp/nope/reconnect", "{}");
    assert_eq!(r.status, 404);
    assert_eq!(r.json().str("error", ""), "no MCP server nope");
    let r = server.post_json("/api/tools/mcp/nope/enabled", "{\"enabled\":true}");
    assert_eq!(r.status, 404);
    assert_eq!(r.json().str("error", ""), "no MCP server nope");

    // add a disabled stdio server with secrets; redacted in the view, stored as given
    let body = json::write(&Value::obj([(
        "fake",
        Value::obj([
            ("command", Value::Str(bin.clone())),
            ("disabled", Value::Bool(true)),
            (
                "env",
                Value::obj([
                    ("TOKEN", Value::Str("secret".into())),
                    ("EMPTY", Value::Str(String::new())),
                    ("N", Value::Long(3)),
                ]),
            ),
        ]),
    )]));
    let r = server.post_json("/api/tools/mcp", &body);
    assert_eq!(r.status, 200, "{}", r.text());
    let v = r.json();
    let view = &v.as_array().unwrap()[0];
    assert_eq!(view.str("name", ""), "fake");
    assert_eq!(view.str("type", ""), "stdio");
    assert_eq!(view.str("state", ""), "DISABLED");
    assert!(view.get("error").unwrap().is_null());
    let cfg_env = view.get("config").unwrap().map("env").unwrap();
    assert_eq!(cfg_env.get("TOKEN").unwrap().as_str(), Some("••••••"));
    assert_eq!(cfg_env.get("EMPTY").unwrap().as_str(), Some(""));
    assert_eq!(cfg_env.get("N").unwrap().as_str(), Some("••••••"));
    assert!(view.list("tools").unwrap().is_empty());
    let stored = server.server.tools_config().mcp_servers();
    let stored_fake = stored.get("fake").unwrap();
    assert_eq!(
        stored_fake.get("env").unwrap().as_object().unwrap().get("TOKEN").and_then(Value::as_str),
        Some("secret")
    );
    assert_eq!(
        stored_fake.get("disabled").and_then(Value::as_bool),
        Some(true)
    );

    // enable through the route: connects synchronously and lists the two tools
    let r = server.post_json("/api/tools/mcp/fake/enabled", "{\"enabled\":true}");
    assert_eq!(r.status, 200, "{}", r.text());
    let v = r.json();
    assert_eq!(v.str("state", ""), "CONNECTED");
    assert_eq!(v.str("serverName", ""), "fake");
    assert_eq!(v.str("serverVersion", ""), "0.1");
    assert_eq!(v.str("instructions", ""), "for tests");
    assert!(v.get("connectedAt").and_then(Value::as_i64).unwrap_or(0) > 0);
    let tools = v.list("tools").unwrap();
    assert_eq!(tools.len(), 2);
    assert_eq!(tools[0].str("name", ""), "echo");
    assert_eq!(tools[0].str("function", ""), "fake__echo");
    assert_eq!(tools[0].str("description", ""), "Echo the text");
    assert_eq!(tools[1].str("function", ""), "fake__fail");
    let stored = server.server.tools_config().mcp_servers();
    let stored_fake = stored.get("fake").unwrap();
    assert!(!stored_fake.contains_key("disabled"));
    assert_eq!(
        stored_fake.get("env").unwrap().as_object().unwrap().get("TOKEN").and_then(Value::as_str),
        Some("secret")
    );

    // tools join /api/tools and /api/tools/call through the W4 registry seam
    let r = server.get("/api/tools");
    let ov = r.json();
    let listed: Vec<&str> = ov
        .list("tools")
        .unwrap()
        .iter()
        .map(|t| t.str("name", ""))
        .collect();
    assert_eq!(listed.first(), Some(&"web_search"));
    assert_eq!(&listed[listed.len() - 2..], ["fake__echo", "fake__fail"]);
    let echo = ov
        .list("tools")
        .unwrap()
        .iter()
        .find(|t| t.str("name", "") == "fake__echo")
        .unwrap();
    assert_eq!(echo.str("source", ""), "fake");
    assert_eq!(echo.str("description", ""), "Echo the text (MCP server fake)");
    assert_eq!(echo.get("enabled").and_then(Value::as_bool), Some(true));
    assert!(echo.get("parameters").unwrap().map("properties").unwrap().contains_key("text"));
    assert_eq!(ov.list("servers").unwrap()[0].str("state", ""), "CONNECTED");
    let (status, cv) = call_tool(&server, "fake__echo", Value::obj([("text", Value::Str("hi".into()))]));
    assert_eq!(status, 200, "{}", json::write(&cv));
    assert_eq!(cv.str("content", ""), "echo: hi");
    assert_eq!(cv.get("error").and_then(Value::as_bool), Some(false));
    assert!(cv.get("millis").and_then(Value::as_i64).is_some());
    let (status, cv) = call_tool(&server, "fake__fail", Value::obj(std::iter::empty::<(&str, Value)>()));
    assert_eq!(status, 200, "{}", json::write(&cv));
    assert_eq!(cv.str("content", ""), "it failed");
    assert_eq!(cv.get("error").and_then(Value::as_bool), Some(true));

    // a masked env value sent back keeps the stored secret
    let body = json::write(&Value::obj([(
        "fake",
        Value::obj([
            ("command", Value::Str(bin.clone())),
            ("env", Value::obj([("TOKEN", Value::Str("••••••".into()))])),
        ]),
    )]));
    let r = server.post_json("/api/tools/mcp", &body);
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.json().as_array().unwrap()[0].str("state", ""), "CONNECTED");
    let stored = server.server.tools_config().mcp_servers();
    assert_eq!(
        stored.get("fake").unwrap().get("env").unwrap().as_object().unwrap().get("TOKEN").and_then(Value::as_str),
        Some("secret")
    );
    assert_eq!(
        r.json().as_array().unwrap()[0].get("config").unwrap().map("env").unwrap().get("TOKEN").and_then(Value::as_str),
        Some("••••••")
    );

    // disable clears the tools; reconnect still connects as Java's McpManager.reconnect does
    let r = server.post_json("/api/tools/mcp/fake/enabled", "{\"enabled\":false}");
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.json().str("state", ""), "DISABLED");
    assert!(r.json().list("tools").unwrap().is_empty());
    assert_eq!(
        server.server.tools_config().mcp_servers().get("fake").unwrap().get("disabled").and_then(Value::as_bool),
        Some(true)
    );
    let r = server.post_json("/api/tools/mcp/fake/reconnect", "{}");
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.json().str("state", ""), "CONNECTED");
    assert_eq!(r.json().list("tools").unwrap().len(), 2);

    // remove disconnects and forgets the entry
    let r = server.request("DELETE", "/api/tools/mcp/fake", None, &[]);
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.json().str("removed", ""), "fake");
    let (status, _) = call_tool(&server, "fake__echo", Value::obj([("text", Value::Str("hi".into()))]));
    assert_eq!(status, 404);
    assert!(server.server.tools_config().mcp_servers().is_empty());
}

#[test]
fn console_server_connects_configured_mcp_servers_on_start() {
    let Some(bin) = fake_server_binary() else { return };
    let dir = tempfile::tempdir().unwrap();
    let tools_file = dir.path().join("tools.json");
    let root = Value::obj([(
        "mcpServers",
        Value::obj([(
            "cfg",
            Value::obj([("command", Value::Str(bin))]),
        )]),
    )]);
    std::fs::write(&tools_file, format!("{}\n", json::write(&root))).unwrap();
    let props = WebProperties {
        settings_file: dir.path().join("jllm-web.properties").display().to_string(),
        tools_file: tools_file.display().to_string(),
        kv_cache: false,
        kv_cache_dir: dir.path().join("kv-cache").display().to_string(),
        model_dirs: Vec::new(),
        ..WebProperties::defaults()
    };
    let server = ConsoleServer::new(props, "127.0.0.1", 0, Options::defaults()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let list = server.mcp().list();
        if !list.is_empty() && list[0].state == McpState::Connected {
            assert_eq!(list[0].name, "cfg");
            assert_eq!(list[0].tools.len(), 2);
            assert_eq!(list[0].tools[0].function, "cfg__echo");
            break;
        }
        assert!(Instant::now() < deadline, "configured server did not connect: {:?}", server.mcp().list());
        thread::sleep(Duration::from_millis(20));
    }
    drop(server);
}

#[test]
fn mcp_start_connects_configured_servers_and_refresh_notification() {
    let Some(bin) = fake_server_binary() else { return };
    let dir = tempfile::tempdir().unwrap();
    let props = WebProperties {
        tools_file: dir.path().join("tools.json").display().to_string(),
        ..WebProperties::defaults()
    };
    let entry = json::parse_object(&json::write(&Value::obj([
        ("command", Value::Str(bin.clone())),
        ("args", Value::Array(vec![Value::Str("--refresh-test".into())])),
        ("disabled", Value::Bool(false)),
    ])))
    .unwrap();
    let mut mcp_servers = IndexMap::new();
    mcp_servers.insert("auto".to_string(), Value::Object(entry));
    let file_root = Value::obj([("mcpServers", Value::Object(mcp_servers))]);
    std::fs::write(&props.tools_file, format!("{}\n", json::write(&file_root))).unwrap();
    let config = Arc::new(ToolsConfig::load(&props).unwrap());
    let manager = Arc::new(McpManager::new(config));
    manager.start();
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let list = manager.list();
        if !list.is_empty() && list[0].state == McpState::Connected {
            assert_eq!(list[0].tools.len(), 2);
            break;
        }
        assert!(Instant::now() < deadline, "server did not connect: {:?}", manager.list());
        thread::sleep(Duration::from_millis(20));
    }
    let tools = manager.tools();
    assert_eq!(tools.len(), 2);
    assert_eq!(tools[0].name(), "auto__echo");
    // tools/call with the magic word triggers notifications/tools/list_changed; the manager refreshes the list
    let echo = tools[0].clone();
    let args = json::parse_object("{\"text\":\"trigger\"}").unwrap();
    let out = echo.call(&args).unwrap();
    assert_eq!(out, "echo: trigger");
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let list = manager.list();
        if list[0].tools.len() == 3 {
            assert_eq!(list[0].tools[2].function, "auto__added");
            assert_eq!(list[0].tools[2].description, "Added later");
            break;
        }
        assert!(Instant::now() < deadline, "tools did not refresh: {:?}", manager.list());
        thread::sleep(Duration::from_millis(20));
    }
    manager.shutdown();
    assert_eq!(manager.list()[0].state, McpState::Disabled);
}

#[test]
fn mcp_http_and_sse_servers_through_routes() {
    // Streamable HTTP through POST /api/tools/mcp with headers, session, protocol version and DELETE
    let (stub, state) = http_mcp_stub();
    let server = TestServer::start(None);
    let body = json::write(&Value::obj([(
        "remote",
        Value::obj([
            ("type", Value::Str("http".into())),
            ("url", Value::Str(stub.url("/mcp"))),
            (
                "headers",
                Value::obj([("Authorization", Value::Str("Bearer abc".into()))]),
            ),
        ]),
    )]));
    let r = server.post_json("/api/tools/mcp", &body);
    assert_eq!(r.status, 200, "{}", r.text());
    let v = r.json();
    let view = &v.as_array().unwrap()[0];
    assert_eq!(view.str("type", ""), "http");
    assert_eq!(view.str("state", ""), "CONNECTED");
    assert_eq!(view.str("serverName", ""), "web");
    assert_eq!(view.str("serverVersion", ""), "1");
    assert_eq!(view.list("tools").unwrap()[0].str("function", ""), "remote__add");
    assert_eq!(
        view.get("config").unwrap().map("headers").unwrap().get("Authorization").and_then(Value::as_str),
        Some("••••••")
    );
    assert_eq!(state.seen_auth.lock().unwrap().clone(), Some("Bearer abc".to_string()));
    assert_eq!(state.seen_session.lock().unwrap().clone(), Some("s-42".to_string()));
    assert_eq!(state.seen_protocol.lock().unwrap().clone(), Some("2025-06-18".to_string()));
    let (status, cv) = call_tool(&server, "remote__add", Value::obj(std::iter::empty::<(&str, Value)>()));
    assert_eq!(status, 200, "{}", json::write(&cv));
    assert_eq!(cv.str("content", ""), "3");
    assert_eq!(cv.get("error").and_then(Value::as_bool), Some(false));
    let r = server.request("DELETE", "/api/tools/mcp/remote", None, &[]);
    assert_eq!(r.status, 200, "{}", r.text());
    assert!(state.saw_delete.load(Ordering::SeqCst));
    assert_eq!(state.delete_session.lock().unwrap().clone(), Some("s-42".to_string()));

    // Legacy SSE: type inferred from a URL ending in /sse
    let sse_stub = SseStub::start();
    let body = json::write(&Value::obj([(
        "legacy",
        Value::obj([("url", Value::Str(sse_stub.url("/sse")))]),
    )]));
    let r = server.post_json("/api/tools/mcp", &body);
    assert_eq!(r.status, 200, "{}", r.text());
    let v = r.json();
    let view = &v.as_array().unwrap()[0];
    assert_eq!(view.str("type", ""), "sse");
    assert_eq!(view.str("state", ""), "CONNECTED");
    assert_eq!(view.str("serverName", ""), "sse");
    assert_eq!(view.list("tools").unwrap()[0].str("function", ""), "legacy__echo");
    let (status, cv) = call_tool(&server, "legacy__echo", Value::obj(std::iter::empty::<(&str, Value)>()));
    assert_eq!(status, 200, "{}", json::write(&cv));
    assert_eq!(cv.str("content", ""), "over sse");
    let r = server.request("DELETE", "/api/tools/mcp/legacy", None, &[]);
    assert_eq!(r.status, 200, "{}", r.text());
}

#[test]
fn mcp_tools_join_the_chat_tool_loop() {
    let Some(bin) = fake_server_binary() else { return };
    let Some(tok) = tokenizer() else { return };
    let server = TestServer::start(None);
    let body = json::write(&Value::obj([(
        "fake",
        Value::obj([("command", Value::Str(bin))]),
    )]));
    let r = server.post_json("/api/tools/mcp", &body);
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.json().as_array().unwrap()[0].str("state", ""), "CONNECTED");

    let call = "<tool_call>\n{\"name\": \"fake__echo\", \"arguments\": {\"text\": \"hello\"}}\n</tool_call>";
    let model = script_model(tok.clone(), 8192, move |prompt| {
        if prompt.contains("echo: hello") {
            "It echoed.".to_string()
        } else {
            call.to_string()
        }
    });
    register_model(&server, "fake", &tok, model);
    let r = server.post_json(
        "/api/chat",
        "{\"model\":\"fake\",\"messages\":[{\"role\":\"user\",\"content\":\"Echo hello\"}],\"tools\":[\"fake__echo\"],\"temperature\":0,\"max_tokens\":128}",
    );
    assert_eq!(r.status, 200, "{}", r.text());
    let events = sse_events(&r.text());
    assert_eq!(
        events[0].list("tools").unwrap().iter().filter_map(Value::as_str).collect::<Vec<_>>(),
        vec!["fake__echo"]
    );
    let tool_call = events
        .iter()
        .find(|e| e.str("type", "") == "tool_call")
        .expect("tool_call event");
    assert_eq!(tool_call.str("name", ""), "fake__echo");
    assert_eq!(
        tool_call.get("arguments").unwrap().get("text").and_then(Value::as_str),
        Some("hello")
    );
    let result = events
        .iter()
        .find(|e| e.str("type", "") == "tool_result")
        .expect("tool_result event");
    assert_eq!(result.str("content", ""), "echo: hello");
    assert_eq!(result.get("error").and_then(Value::as_bool), Some(false));
    let deltas: String = events
        .iter()
        .filter(|e| e.str("type", "") == "delta")
        .map(|e| e.str("content", ""))
        .collect();
    assert_eq!(deltas, "It echoed.");
    assert_eq!(events.last().unwrap().str("finish_reason", ""), "stop");
}

#[test]
fn stdio_process_exit_reports_status_and_closes_requests() {
    if !Path::new("/bin/sh").is_file() {
        eprintln!("SKIPPED: /bin/sh is absent");
        return;
    }
    let t = StdioTransport::new(
        "dead",
        "/bin/sh",
        vec!["-c".into(), "echo oops >&2; sleep 0.1; exit 3".into()],
        IndexMap::new(),
        None,
    )
    .unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while !t.is_closed() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(20));
    }
    assert!(t.is_closed(), "process exit was not observed");
    let why = t.closed_reason().unwrap_or_default();
    assert!(why.contains("the server process exited with status 3"), "{why}");
    assert!(why.contains("oops"), "{why}");
    let err = t.request("tools/list", None, Duration::from_secs(5)).unwrap_err();
    assert!(err.message().starts_with("connection closed: the server process exited"), "{err}");
}

#[test]
fn http_transport_error_status_messages_match_java() {
    let server = StubServer::start(|_| HttpResp {
        status: 401,
        headers: Vec::new(),
        body: b"  denied  ".to_vec(),
    });
    let t = HttpTransport::new(server.url("/mcp"), IndexMap::new());
    let err = t.request("initialize", None, T).unwrap_err();
    assert_eq!(
        err.message(),
        "HTTP 401 (check the server's authorization header): denied"
    );

    let server = StubServer::start(|req| {
        let msg = json::parse(&String::from_utf8_lossy(&req.body)).unwrap();
        let method = msg.str("method", "");
        if method == "initialize" {
            let answer = json::write(&Value::obj([
                ("jsonrpc", Value::Str("2.0".into())),
                ("id", msg.get("id").cloned().unwrap_or(Value::Null)),
                (
                    "result",
                    Value::obj([
                        ("protocolVersion", Value::Str("2025-06-18".into())),
                        ("serverInfo", Value::obj([("name", Value::Str("s".into()))])),
                    ]),
                ),
            ]));
            let mut resp = HttpResp::json(answer);
            resp.headers.push(("Mcp-Session-Id".into(), "s-1".into()));
            resp
        } else {
            HttpResp {
                status: 404,
                headers: Vec::new(),
                body: b"expired".to_vec(),
            }
        }
    });
    let t = HttpTransport::new(server.url("/mcp"), IndexMap::new());
    t.request("initialize", None, T).unwrap();
    let err = t
        .request("tools/list", Some(Value::obj(std::iter::empty::<(&str, Value)>())), T)
        .unwrap_err();
    assert_eq!(err.message(), "HTTP 404 (session expired: reconnect): expired");
}
