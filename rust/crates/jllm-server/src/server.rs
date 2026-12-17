//! Port of `server/HttpServer.java`: a small HTTP/1.1 server on plain sockets, one OS thread per connection.
//!
//! Supports keep-alive, `Content-Length` and chunked request bodies, chunked streaming responses (SSE), an
//! HTTP/1.0 fallback, read and write timeouts, a cap on simultaneous connections (a permit is taken *before*
//! `accept`, so connections over the cap wait in the kernel backlog) and the disconnect probe: while a request is
//! handled a second thread watches the socket, and [`Request::cancel`] turns true when the client leaves.

use crate::handler::{Handler, HandlerError};
use crate::options::Options;
use crate::request::{read_request, CancelFlag, Input, ReadError};
use crate::response::{error_json, Out, Response};
use crate::sync::{lock, Semaphore};
use jllm_base::{Error, Result};
use std::collections::HashMap;
use std::io::{self, BufWriter};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// The probe's result when the idle timeout expired after the response.
const TIMEOUT: i32 = -3;

struct Inner {
    listener: TcpListener,
    addr: SocketAddr,
    handler: Arc<dyn Handler>,
    options: Options,
    connections: Arc<Semaphore>,
    closed: AtomicBool,
    open: Mutex<HashMap<u64, TcpStream>>,
    next_id: AtomicU64,
}

/// The server. Cheap to clone: clones share one listener, so one thread can `serve()` while another `close()`s.
#[derive(Clone)]
pub struct HttpServer {
    inner: Arc<Inner>,
}

/// Gives the permit back when the connection thread ends (or never started).
struct Permit(Arc<Semaphore>);

impl Drop for Permit {
    fn drop(&mut self) {
        self.0.release();
    }
}

impl HttpServer {
    /// Binds `host:port` (port 0 = any free port, see [`HttpServer::port`]).
    pub fn bind(host: &str, port: u16, options: Options, handler: impl Handler) -> Result<HttpServer> {
        let addr = (host, port)
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| Error::invalid(format!("cannot resolve {host}")))?;
        let listener = TcpListener::bind(addr)?;
        let addr = listener.local_addr()?;
        Ok(HttpServer {
            inner: Arc::new(Inner {
                listener,
                addr,
                handler: Arc::new(handler),
                connections: Arc::new(Semaphore::new(options.max_connections as usize)),
                options,
                closed: AtomicBool::new(false),
                open: Mutex::new(HashMap::new()),
                next_id: AtomicU64::new(0),
            }),
        })
    }

    /// The port the server listens on.
    pub fn port(&self) -> u16 {
        self.inner.addr.port()
    }

    /// Accepts connections until [`HttpServer::close`]; blocks the calling thread.
    pub fn serve(&self) {
        let inner = &self.inner;
        while !inner.closed.load(Ordering::Acquire) {
            // hold the permit before accept() so connections beyond the cap wait in the kernel backlog
            if !inner.connections.try_acquire(Duration::from_millis(100)) {
                continue;
            }
            let permit = Permit(inner.connections.clone());
            let stream = match inner.listener.accept() {
                Ok((s, _)) => s,
                Err(_) => {
                    drop(permit);
                    if inner.closed.load(Ordering::Acquire) {
                        return;
                    }
                    thread::sleep(Duration::from_millis(100)); // e.g. out of file descriptors: back off
                    continue;
                }
            };
            if inner.closed.load(Ordering::Acquire) {
                return; // the wake-up connection of close()
            }
            let inner2 = inner.clone();
            // if the thread cannot be started the closure is dropped, which drops the socket and the permit
            let _ = thread::Builder::new()
                .name("http-conn".into())
                .spawn(move || connection(inner2, stream, permit));
        }
    }

    /// Stops accepting and drops every open connection.
    pub fn close(&self) {
        let inner = &self.inner;
        if inner.closed.swap(true, Ordering::AcqRel) {
            return;
        }
        // a blocked accept() is woken by a connection to ourselves
        let mut wake = inner.addr;
        if wake.ip().is_unspecified() {
            wake.set_ip(if wake.is_ipv4() { [127, 0, 0, 1].into() } else { std::net::Ipv6Addr::LOCALHOST.into() });
        }
        let _ = TcpStream::connect_timeout(&wake, Duration::from_millis(500));
        for s in lock(&inner.open).values() {
            let _ = s.shutdown(Shutdown::Both);
        }
    }
}

fn connection(inner: Arc<Inner>, stream: TcpStream, _permit: Permit) {
    let id = inner.next_id.fetch_add(1, Ordering::Relaxed);
    let socket = match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    };
    if let Ok(reg) = stream.try_clone() {
        lock(&inner.open).insert(id, reg);
    }
    // client went away (or the read timeout expired): nothing to report
    let _ = run_connection(&inner, stream, &socket);
    let _ = socket.shutdown(Shutdown::Both);
    lock(&inner.open).remove(&id);
}

fn run_connection(inner: &Inner, stream: TcpStream, socket: &TcpStream) -> io::Result<()> {
    let opts = &inner.options;
    stream.set_nodelay(true)?;
    let timeout = (opts.read_timeout_ms > 0).then(|| Duration::from_millis(opts.read_timeout_ms as u64));
    stream.set_read_timeout(timeout)?;
    let out: Out = Arc::new(Mutex::new(BufWriter::with_capacity(1 << 16, stream.try_clone()?)));
    let mut input = Input::new(stream);
    while !inner.closed.load(Ordering::Acquire) {
        let req = match read_request(&mut input, &out, opts) {
            Ok(Some(r)) => r,
            Ok(None) => return Ok(()),
            Err(ReadError::Http(status, msg)) => {
                let mut res = Response::new(
                    out.clone(),
                    socket.try_clone()?,
                    opts.write_timeout_ms,
                    false,
                    opts.cors_origin.clone(),
                    false,
                    false,
                    CancelFlag::new(),
                );
                res.send(status, "application/json", error_json("invalid_request_error", &msg).as_bytes())?;
                return Ok(());
            }
            Err(ReadError::Io(_)) => return Ok(()),
        };
        let keep_alive = !req.http10
            && !req.headers.get("connection").unwrap_or("").eq_ignore_ascii_case("close");
        // the body has been consumed: from here on the socket is idle inbound
        let probe = Probe::start(&input, socket, req.cancel.clone());
        let mut res = Response::new(
            out.clone(),
            socket.try_clone()?,
            opts.write_timeout_ms,
            keep_alive,
            opts.cors_origin.clone(),
            req.method == "HEAD",
            !req.http10,
            req.cancel.clone(),
        );
        let handled = catch_unwind(AssertUnwindSafe(|| inner.handler.handle(&req, &mut res)))
            .unwrap_or_else(|p| Err(HandlerError::Failed(panic_message(p))));
        let outcome = handled.and_then(|()| {
            if !res.started() {
                // the handler had nothing to say: same JSON shape as every other error
                let msg = format!("not found: {}", req.target);
                res.send(404, "application/json", error_json("invalid_request_error", &msg).as_bytes())?;
            }
            res.end()?;
            Ok(())
        });
        if let Err(e) = outcome {
            if matches!(e, HandlerError::Io(_)) && (res.started() || req.cancel.is_set()) {
                return Ok(()); // the client went away (mid-stream or while queued): drop the connection quietly
            }
            eprintln!("error handling {} {}:\n{e}", req.method, req.target);
            if !res.started() {
                res.send(500, "application/json", error_json("server_error", "internal server error").as_bytes())?;
            } else {
                // A stream that died must not look complete: unless the handler ended it itself (after
                // reporting the error in-band), cut it off without the chunked terminator.
                if !res.ended() {
                    res.cut_off();
                }
                return Ok(());
            }
        }
        if !keep_alive || !probe.next_request() {
            return Ok(());
        }
    }
    Ok(())
}

fn panic_message(p: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        format!("panic: {s}")
    } else if let Some(s) = p.downcast_ref::<String>() {
        format!("panic: {s}")
    } else {
        "panic".to_string()
    }
}

/// Watches the connection while its request is handled: a thread blocks on the socket, which reports EOF (or an
/// error) as soon as the client closes, so a generation can be cancelled even when nothing is being written to the
/// client (non-streaming requests), and before the first failed write for streams. A byte it sees instead is the
/// start of the next (pipelined) request; it is only peeked, so it stays in the stream. After the response a read
/// timeout is the keep-alive idle timeout.
struct Probe {
    handle: Option<JoinHandle<i32>>,
    response_done: Arc<AtomicBool>,
    /// The result when there is no thread: 1 = a next request may be there, -1 = the client is gone.
    immediate: i32,
}

impl Probe {
    fn start(input: &Input, socket: &TcpStream, gone: CancelFlag) -> Probe {
        let response_done = Arc::new(AtomicBool::new(false));
        if input.buffered() > 0 {
            // a pipelined request is already in the buffer: nothing to watch for, as in Java where the probe's
            // read returns that byte at once
            return Probe { handle: None, response_done, immediate: 1 };
        }
        let Ok(s) = socket.try_clone() else {
            gone.cancel();
            return Probe { handle: None, response_done, immediate: -1 };
        };
        let done = response_done.clone();
        let handle = thread::Builder::new().name("http-probe".into()).spawn(move || run_probe(s, gone, done)).ok();
        Probe { handle, response_done, immediate: 1 }
    }

    /// Called once the response is complete; waits for the next request's first byte. True when it arrived (it is
    /// still in the stream), false when the client is gone or the idle timeout expired.
    fn next_request(self) -> bool {
        self.response_done.store(true, Ordering::Release);
        match self.handle {
            Some(h) => h.join().unwrap_or(-1) >= 0,
            None => self.immediate >= 0,
        }
    }
}

fn run_probe(s: TcpStream, gone: CancelFlag, response_done: Arc<AtomicBool>) -> i32 {
    let mut b = [0u8; 1];
    loop {
        match s.peek(&mut b) {
            Ok(0) => {
                gone.cancel();
                return -1;
            }
            Ok(_) => return 1,
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                if response_done.load(Ordering::Acquire) {
                    return TIMEOUT; // nothing arrived after the response: an idle connection
                }
                // the response is still being produced: keep watching
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => {
                gone.cancel();
                return -1;
            }
        }
    }
}
