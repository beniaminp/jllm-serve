//! Port of the connection cases of `ServerTest.java` that need no model: keep-alive, pipelining, timeouts,
//! oversized bodies, HTTP/1.0, disconnect detection, the connection cap, 404 / 405 / CORS preflight; plus the
//! handler interface (`Reply`, the cancellation flag).

mod common;

use common::*;
use jllm_server::{CancelFlag, HandlerError, Options, Reply, Request, Response, RouteHandler, Routes};
use std::io::{Read, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

fn get(path: &str) -> String {
    format!("GET {path} HTTP/1.1\r\nHost: x\r\n\r\n")
}

#[test]
fn keep_alive_serves_two_requests_on_one_connection() {
    let f = Fixture::start(options(None), stub);
    let mut s = f.connect();
    s.write_all(b"POST /echo HTTP/1.1\r\nContent-Length: 2\r\n\r\nhi").unwrap();
    let (a, head, _) = read_response(&mut s);
    assert_eq!(a, 200);
    assert!(head.contains("Connection: keep-alive\r\n"));
    s.write_all(get("/health").as_bytes()).unwrap();
    let (b, _, body) = read_response(&mut s);
    assert_eq!((b, body.as_slice()), (200, &b"{\"status\":\"ok\"}"[..]));
}

#[test]
fn pipelined_requests_are_answered_in_order() {
    let f = Fixture::start(options(None), stub);
    let raw = format!(
        "{}POST /echo HTTP/1.1\r\nContent-Length: 5\r\n\r\nbody!{}",
        get("/health"),
        get("/nope")
    );
    let out = text(&f.exchange(raw.as_bytes()));
    let first = out.find("{\"status\":\"ok\"}").unwrap();
    let second = out.find("body!").unwrap();
    let third = out.find("not found: /nope").unwrap();
    assert!(first < second && second < third, "{out}");
    assert_eq!(out.matches("HTTP/1.1 ").count(), 3);
}

#[test]
fn idle_keep_alive_connection_is_closed_silently_after_the_read_timeout() {
    let f = Fixture::start(options(None), stub);
    let mut s = f.connect();
    s.write_all(get("/health").as_bytes()).unwrap();
    read_response(&mut s);
    let t0 = Instant::now();
    let mut b = [0u8; 1];
    assert_eq!(s.read(&mut b).unwrap(), 0);
    let ms = t0.elapsed().as_millis();
    assert!((350..1200).contains(&ms), "closed after {ms} ms");
}

#[test]
fn a_request_trickled_within_the_per_read_timeout_still_times_out_with_408() {
    let f = Fixture::start(options(None), stub);
    let mut s = f.connect();
    s.write_all(b"GET /health HTTP/1.1\r\nHost: x\r\nX-Slow: ").unwrap();
    let t0 = Instant::now();
    for _ in 0..10 {
        thread::sleep(Duration::from_millis(150)); // each byte arrives well within the 400 ms read timeout
        if s.write_all(b"x").is_err() {
            break;
        }
    }
    let out = text(&read_to_end(&mut s));
    assert!(out.starts_with("HTTP/1.1 408 Request Timeout\r\n"), "{out}");
    assert!(out.contains("request not received within 400 ms"));
    assert!(t0.elapsed() < Duration::from_millis(1500));
}

#[test]
fn a_stalled_body_is_dropped_without_a_response() {
    let f = Fixture::start(options(None), stub);
    let mut s = f.connect();
    s.write_all(b"POST /echo HTTP/1.1\r\nContent-Length: 10\r\n\r\nabc").unwrap();
    assert!(read_to_end(&mut s).is_empty());
}

#[test]
fn oversized_bodies_are_refused_with_413() {
    let f = Fixture::start(options(None), stub); // max-body-bytes = 1024
    let out = text(&f.exchange(b"POST /echo HTTP/1.1\r\nContent-Length: 1025\r\n\r\n"));
    assert!(out.starts_with("HTTP/1.1 413 Content Too Large\r\n"), "{out}");
    assert!(out.contains("request body larger than 1024 bytes"));
    assert!(out.contains("Connection: close\r\n"));
    // exactly the limit is fine
    let mut raw = b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 1024\r\n\r\n".to_vec();
    raw.extend(std::iter::repeat_n(b'a', 1024));
    assert!(text(&f.exchange(&raw)).contains("{\"bytes\":1024}"));
    // a chunk size that overflows when added to what was already received (ServerTest L3)
    let chunked = b"POST /echo HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n7fffffffffffffff\r\n";
    assert!(text(&f.exchange(chunked)).starts_with("HTTP/1.1 413"));
}

#[test]
fn a_large_server_max_body_bytes_is_honoured() {
    let o = Options::new(400, 1000, 16, 64 * 1024, None).unwrap();
    let f = Fixture::start(o, stub);
    let mut raw = b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 40000\r\n\r\n".to_vec();
    raw.extend(std::iter::repeat_n(b'a', 40000));
    assert!(text(&f.exchange(&raw)).contains("{\"bytes\":40000}"));
}

#[test]
fn http10_gets_no_keep_alive_and_no_chunking() {
    let f = Fixture::start(options(None), stub);
    let mut s = f.connect();
    s.write_all(b"GET /health HTTP/1.0\r\nConnection: keep-alive\r\n\r\n").unwrap();
    let out = text(&read_to_end(&mut s)); // the server closes: read_to_end returns
    assert!(out.starts_with("HTTP/1.1 200 OK\r\n") && out.contains("Connection: close\r\n"), "{out}");
    let out = text(&f.exchange(b"GET /stream HTTP/1.0\r\n\r\n"));
    assert!(!out.contains("Transfer-Encoding"), "{out}");
    assert!(out.ends_with("data: {\"n\":1}\n\ndata: h\u{e9}llo \u{2713}\n\ndata: [DONE]\n\n"), "{out}");
}

#[test]
fn streams_are_chunked_on_http11() {
    let f = Fixture::start(options(None), stub);
    let out = text(&f.exchange(get("/stream").as_bytes()));
    assert!(out.contains("Transfer-Encoding: chunked\r\n") && out.contains("Cache-Control: no-cache\r\n"), "{out}");
    assert!(out.ends_with("\r\n0\r\n\r\n"), "{out:?}");
}

#[test]
fn not_found_and_method_not_allowed_have_the_json_error_shape() {
    let f = Fixture::start(options(None), stub);
    let out = text(&f.exchange(get("/nope?x=1").as_bytes()));
    assert!(out.starts_with("HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\n"), "{out}");
    assert!(out.ends_with("{\"error\":{\"message\":\"not found: /nope\",\"type\":\"invalid_request_error\"}}"));
    // a handler that answers nothing gets the server's own 404 with the whole target
    let out = text(&f.exchange(get("/nothing?q=1").as_bytes()));
    assert!(out.contains("not found: /nothing?q=1"), "{out}");
    let out = text(&f.exchange(get("/v1/chat/completions").as_bytes()));
    assert!(out.starts_with("HTTP/1.1 405 Method Not Allowed\r\n") && out.contains("use POST"), "{out}");
}

#[test]
fn cors_headers_follow_server_cors_origin() {
    let pre = b"OPTIONS /v1/chat/completions HTTP/1.1\r\nOrigin: http://o\r\n\r\n";
    let plain = Fixture::start(options(None), stub);
    let out = text(&plain.exchange(pre));
    assert!(out.starts_with("HTTP/1.1 204 No Content\r\n") && !out.contains("Access-Control"), "{out}");
    let star = Fixture::start(options(Some("*")), stub);
    let out = text(&star.exchange(pre));
    assert!(out.contains("Access-Control-Allow-Origin: *\r\n") && !out.contains("Vary"), "{out}");
    assert!(out.contains("Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"));
    let one = Fixture::start(options(Some("https://a.example")), stub);
    let out = text(&one.exchange(get("/health").as_bytes()));
    assert!(out.contains("Access-Control-Allow-Origin: https://a.example\r\nVary: Origin\r\n"), "{out}");
    // errors of the HTTP layer carry them too
    let out = text(&one.exchange(b"GET\r\n\r\n"));
    assert!(out.starts_with("HTTP/1.1 400") && out.contains("Access-Control-Allow-Origin"), "{out}");
}

#[test]
fn head_gets_headers_only() {
    let f = Fixture::start(options(None), stub);
    let out = text(&f.exchange(b"HEAD /health HTTP/1.1\r\n\r\n"));
    assert!(out.contains("Content-Length: 15\r\n") && out.ends_with("\r\n\r\n"), "{out:?}");
}

#[test]
fn a_failing_handler_is_a_500_and_the_connection_survives() {
    let f = Fixture::start(options(None), stub);
    let mut s = f.connect();
    s.write_all(get("/throw").as_bytes()).unwrap();
    let (st, head, body) = read_response(&mut s);
    assert_eq!(st, 500, "{head}");
    assert!(text(&body).contains("\"server_error\"") && text(&body).contains("internal server error"));
    assert!(head.contains("Connection: keep-alive"));
    s.write_all(get("/health").as_bytes()).unwrap();
    assert_eq!(read_response(&mut s).0, 200);
}

#[test]
fn a_stream_that_fails_is_cut_off_without_the_terminator() {
    let f = Fixture::start(options(None), stub);
    let out = text(&f.exchange(get("/stream-fail").as_bytes()));
    assert!(out.contains("data: {\"n\":1}") && !out.contains("0\r\n\r\n"), "{out:?}");
    let out = text(&f.exchange(get("/stream-end-fail").as_bytes()));
    assert!(out.ends_with("\r\n0\r\n\r\n"), "ended by the handler itself: {out:?}");
}

#[test]
fn expect_100_continue_is_answered_before_the_body() {
    let f = Fixture::start(options(None), stub);
    let mut s = f.connect();
    s.write_all(b"POST /echo HTTP/1.1\r\nExpect: 100-continue\r\nContent-Length: 5\r\n\r\n").unwrap();
    let mut b = [0u8; 25];
    s.read_exact(&mut b).unwrap();
    assert_eq!(&b, b"HTTP/1.1 100 Continue\r\n\r\n");
    s.write_all(b"hello").unwrap();
    assert_eq!(read_response(&mut s).0, 200);
}

/// Handler of the disconnect tests: loops "generating" until the client is gone, as the engine does with the flag.
struct Gen {
    stream: bool,
    steps: Arc<AtomicUsize>,
    saw_flag: Arc<AtomicBool>,
    finished: Arc<AtomicBool>,
}

impl RouteHandler for Gen {
    fn route(&self, req: &Request, _cors: bool) -> Result<Reply, HandlerError> {
        let (steps, saw, fin) = (self.steps.clone(), self.saw_flag.clone(), self.finished.clone());
        let work = move |res: Option<&mut Response>, cancel: &CancelFlag| -> Result<(), HandlerError> {
            let mut res = res;
            for _ in 0..100_000 {
                if cancel.is_set() {
                    saw.store(true, Ordering::SeqCst);
                    break;
                }
                steps.fetch_add(1, Ordering::SeqCst);
                thread::sleep(Duration::from_millis(2));
                if let Some(r) = res.as_deref_mut() {
                    r.write("data: tok\n\n")?;
                }
            }
            fin.store(true, Ordering::SeqCst);
            Ok(())
        };
        if self.stream {
            Ok(Reply::stream(200, "text/event-stream", Box::new(move |res, c| work(Some(res), c))))
        } else {
            let cancel = req.cancel.clone();
            work(None, &cancel)?;
            Ok(Reply::full(200, "text/plain", "done"))
        }
    }
}

fn disconnect(stream: bool) {
    let (steps, saw, fin) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    let g = Gen { stream, steps: steps.clone(), saw_flag: saw.clone(), finished: fin.clone() };
    let f = Fixture::start(options(None), Routes(g));
    let mut s = f.connect();
    s.write_all(get("/gen").as_bytes()).unwrap();
    if stream {
        read_headers(&mut s);
    } else {
        thread::sleep(Duration::from_millis(150));
    }
    let at_close = steps.load(Ordering::SeqCst);
    assert!(at_close > 0 && !fin.load(Ordering::SeqCst));
    drop(s);
    wait_until("the generation to stop", 3000, || fin.load(Ordering::SeqCst));
    let settled = steps.load(Ordering::SeqCst);
    thread::sleep(Duration::from_millis(100));
    assert_eq!(steps.load(Ordering::SeqCst), settled, "generation stopped");
    assert!(settled - at_close < 50, "stopped within a few tokens ({} after the close)", settled - at_close);
    if !stream {
        assert!(saw.load(Ordering::SeqCst), "the probe set the cancellation flag");
    }
}

#[test]
fn client_disconnect_during_a_non_streaming_request_sets_the_flag() {
    disconnect(false);
}

#[test]
fn client_disconnect_during_a_stream_stops_the_generation() {
    disconnect(true);
}

#[test]
fn half_closing_the_sending_side_also_counts_as_gone() {
    let (steps, saw, fin) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    let g = Gen { stream: false, steps, saw_flag: saw.clone(), finished: fin.clone() };
    let f = Fixture::start(options(None), Routes(g));
    let mut s = f.connect();
    s.write_all(get("/gen").as_bytes()).unwrap();
    thread::sleep(Duration::from_millis(100));
    s.shutdown(Shutdown::Write).unwrap();
    wait_until("the flag", 3000, || fin.load(Ordering::SeqCst));
    assert!(saw.load(Ordering::SeqCst));
}

#[test]
fn a_pipelined_request_does_not_trip_the_flag() {
    // the probe sees the next request's first byte, not an EOF
    let f = Fixture::start(options(None), |req: &Request, res: &mut Response| {
        thread::sleep(Duration::from_millis(100));
        let gone = req.client_gone();
        res.send_str(200, "text/plain", if gone { "gone" } else { "here" })?;
        Ok(())
    });
    let mut s = f.connect(); // stays open: only a close would count as gone
    s.write_all(format!("{}{}", get("/a"), get("/b")).as_bytes()).unwrap();
    for _ in 0..2 {
        assert_eq!(read_response(&mut s).2, b"here");
    }
}

#[test]
fn a_stalled_stream_client_is_dropped_after_the_write_timeout() {
    let fin = Arc::new(AtomicBool::new(false));
    let failed = Arc::new(AtomicBool::new(false));
    let (fin2, failed2) = (fin.clone(), failed.clone());
    let o = Options::new(2000, 300, 16, 1024, None).unwrap();
    let f = Fixture::start(o, move |req: &Request, res: &mut Response| {
        if req.path == "/big" {
            res.start_stream(200, "text/event-stream")?;
            let chunk = "x".repeat(256 * 1024);
            for _ in 0..4000 {
                if let Err(e) = res.write(&chunk) {
                    failed2.store(true, Ordering::SeqCst);
                    fin2.store(true, Ordering::SeqCst);
                    return Err(e.into());
                }
            }
            fin2.store(true, Ordering::SeqCst);
        } else {
            res.send_str(200, "text/plain", "ok")?;
        }
        Ok(())
    });
    let mut stalled = f.connect();
    stalled.write_all(get("/big").as_bytes()).unwrap();
    read_headers(&mut stalled); // the stream has started; from here on this client never reads again
    let t0 = Instant::now();
    wait_until("the writer to give up", 20_000, || fin.load(Ordering::SeqCst));
    assert!(failed.load(Ordering::SeqCst), "write failed instead of running to the end");
    assert!(t0.elapsed() < Duration::from_secs(15));
    // the server is fine, and the stalled connection gets closed
    assert!(text(&f.exchange(get("/x").as_bytes())).contains("200 OK"));
    stalled.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let mut buf = vec![0u8; 1 << 16];
    while matches!(stalled.read(&mut buf), Ok(n) if n > 0) {}
}

#[test]
fn connections_beyond_the_cap_wait_for_a_permit() {
    let o = Options::new(0, 1000, 2, 1024, None).unwrap(); // read timeout 0: idle connections stay
    let f = Fixture::start(o, stub);
    let mut held = Vec::new();
    for _ in 0..2 {
        let mut s = f.connect();
        s.write_all(get("/health").as_bytes()).unwrap();
        assert_eq!(read_response(&mut s).0, 200);
        held.push(s); // keep-alive: the connection (and its permit) stays
    }
    let mut third = f.connect(); // the kernel accepts it, the server does not
    third.set_read_timeout(Some(Duration::from_millis(400))).unwrap();
    third.write_all(get("/health").as_bytes()).unwrap();
    let mut b = [0u8; 1];
    let e = third.read(&mut b).expect_err("no answer while the cap is reached");
    assert!(matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut));
    drop(held.pop()); // a permit frees up
    third.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    assert_eq!(read_response(&mut third).0, 200);
}

#[test]
fn route_handler_replies_and_headers() {
    struct R;
    impl RouteHandler for R {
        fn route(&self, req: &Request, cors: bool) -> Result<Reply, HandlerError> {
            assert!(!cors);
            match req.path.as_str() {
                "/q" => Ok(Reply::full(200, "text/plain", req.query.clone().unwrap_or_default()).with_header("X-A", "b")),
                _ => Err("nope".into()),
            }
        }
    }
    let f = Fixture::start(options(None), Routes(R));
    let out = text(&f.exchange(get("/q?a=1&b=2").as_bytes()));
    assert!(out.contains("X-A: b\r\n") && out.ends_with("a=1&b=2"), "{out}");
    assert!(text(&f.exchange(get("/z").as_bytes())).starts_with("HTTP/1.1 500"));
}

#[test]
fn close_stops_serve_and_drops_open_connections() {
    let server = jllm_server::HttpServer::bind("127.0.0.1", 0, options(None), stub).unwrap();
    let s2 = server.clone();
    let t = thread::spawn(move || s2.serve());
    let mut c = TcpStream::connect(("127.0.0.1", server.port())).unwrap();
    c.write_all(get("/health").as_bytes()).unwrap();
    read_response(&mut c);
    server.close();
    t.join().unwrap();
    c.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let mut b = [0u8; 1];
    assert!(matches!(c.read(&mut b), Ok(0) | Err(_)));
}

#[test]
fn web_ui_is_the_java_page() {
    let h = jllm_server::web_ui::HTML;
    assert!(h.starts_with("<!doctype html>\n<html><head>") && h.ends_with("</script></body></html>\n"));
    assert!(h.contains("indexOf('\\n\\n')"), "the \\\\ escape of the text block became a single backslash");
}
