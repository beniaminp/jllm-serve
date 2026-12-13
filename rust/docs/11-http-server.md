# 11 HTTP server: sockets, keep-alive, streams, disconnects

This chapter covers `crates/jllm-server` as of work package SV1: the port of `server/HttpServer.java` (733 lines)
and `server/WebUi.java`. The OpenAI API on top of it (`ApiServer`, SV2) is not ported yet. Plan:
[docs/30 §30.9.1](../../docs/30-rust-rewrite.md#3091-decisions-to-take-before-writing-code) (hand-written HTTP on OS
threads) and [§30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages); Java side:
[docs/10 §10.5](../../docs/10-engine-and-server.md#105-http11-from-zero).

Contents: [11.1 In plain words](#111-in-plain-words) · [11.2 What happens to a connection](#112-what-happens-to-a-connection) ·
[11.3 Parsing, byte for byte](#113-parsing-byte-for-byte) · [11.4 Responses and streams](#114-responses-and-streams) ·
[11.5 The disconnect probe](#115-the-disconnect-probe) · [11.6 The handler interface](#116-the-handler-interface-for-sv2) ·
[11.7 What differs from Java](#117-what-differs-from-java) · [11.8 How it is checked](#118-how-it-is-checked) ·
[11.9 Not done](#119-not-done)

---

## 11.1 In plain words

🧸 A restaurant with one waiter per table. The door (`accept`) lets a new guest in only while there is a free table
(`server.max-connections`); the rest wait outside, in the queue the kernel keeps. The waiter reads the order (the
request), hands it to the kitchen (the handler), brings the dish (the response), and then stays at the table for the
next order (keep-alive) until the guest leaves or sits silent for too long (`server.read-timeout-ms`).

For a long answer (a streamed chat) the waiter does not carry every spoonful himself: a second person (the *writer
thread*) walks the plates to the table, so the kitchen never stands still because the guest eats slowly. And a third
person (the *probe*) keeps an eye on the guest's chair: if the guest walks out, the kitchen is told (a flag turns
true) and stops cooking.

## 11.2 What happens to a connection

📐 Java uses one virtual thread per connection. Rust has none, so there is one **OS thread per connection**
(`http-conn`), capped by the same semaphore; at the default 256 that is cheap. The accept loop is `HttpServer::serve`:

```
loop until close():
    permit = semaphore.try_acquire(100 ms)      # taken BEFORE accept: over the cap, clients wait in the kernel backlog
    stream = listener.accept()
    spawn thread http-conn(stream, permit)       # the permit is released when the thread ends, whatever happens
```

`close()` sets a flag, wakes the blocked `accept` with a connection to itself (std cannot interrupt `accept`; Java
closes the socket), and shuts every open connection down. Per connection (`run_connection`):

```
read_request()          # parse, see 11.3.     EOF before a byte: end silently.  Malformed: error response, close.
probe = Probe::start()  # 11.5
handler.handle(req, res)
no response started?   -> 404 {"error":{"message":"not found: <target>","type":"invalid_request_error"}}
res.end()
failed?                -> Io after the response started: close quietly; otherwise log, 500 "internal server error"
                          (a started stream that failed is cut off WITHOUT the 0-chunk, so it never looks complete)
keep-alive and probe.next_request() -> loop, else close
```

Keep-alive is on unless the request is HTTP/1.0 (or has no version) or its `Connection` header is, case-insensitively,
exactly `close` (`keep-alive, close` does **not** count: a Java quirk kept on purpose).

## 11.3 Parsing, byte for byte

📐 Java reads bytes as `char`s, so request line, header names and values are ISO-8859-1 strings. The Rust `Request`
keeps that: each byte becomes the `char` with the same value (`é` as the byte `0xE9` is `'é'`; if a handler echoes it
back it leaves as two UTF-8 bytes, in both servers).

| Rule | Detail |
|---|---|
| line ends | `\n`, with one `\r` before it dropped; a line over 65536 bytes: 431 `request line or header longer than 65536 bytes` |
| leading blank lines | skipped before the request line (stray CRLFs between keep-alive requests) |
| request line | `String.split(" ")` **drops trailing empty parts** (`GET /x ` is two parts, HTTP/1.0). Not 2 or 3 parts, or an empty part: 400 `malformed request line`. Three parts not starting `HTTP/1.`: 400 `unsupported HTTP version`. HTTP/1.1 exactly is keep-alive and chunked; `HTTP/1.2`, `HTTP/1.1x`, two parts: HTTP/1.0 behaviour |
| headers | line sum over 65536: 431 `request headers too large`; name = text before the first `:` (needs index > 0), `trim()`med (every char `<= ' '`) and lower-cased; a line without usable colon is ignored; a repeated name keeps its first position and takes the last value |
| framing | duplicate `Content-Length` / `Transfer-Encoding`: 400 `duplicate <name> header`; both present: 400; `Transfer-Encoding` other than `chunked` (any case): 400 `unsupported Transfer-Encoding`; bad or negative length (`Long.parseLong` after `trim`, so `+5` is fine and 20 digits is not): 400 `malformed Content-Length`; over `server.max-body-bytes`: 413 `request body larger than N bytes` (N clamped to 2³¹−9 as Java does) |
| chunked bodies | **supported** (the task text said "no chunked requests", the Java code has them, docs/10 §10.5 documents them): `size[;ext]` in hex, trailers ignored, the running total checked by *subtracting* (`7fffffffffffffff` after 5 bytes is a 413, not an overflow), CRLF after each chunk required (400 `malformed chunk`), bad size 400 `malformed chunk size` |
| `Expect: 100-continue` | with a body announced and valid, `HTTP/1.1 100 Continue` goes out before the body is read; an oversized body gets its 413 instead |
| deadline | `read_timeout_ms` bounds each socket read (expiry: the connection closes **silently**, no response) and the whole request must arrive within it of the **first byte**, checked after every byte or body read: late means 408 `request not received within N ms`. A client trickling a byte every 150 ms against a 400 ms limit gets its 408 on the first byte after 400 ms |

Differences in mechanics only: the body buffer grows with what arrives (Java allocates `new byte[contentLength]` up
front), so a lying `Content-Length: 2000000000` costs nothing before the data comes.

## 11.4 Responses and streams

📐 `Response` has Java's shape: `header()`, then **either** `send(status, type, body)` **or** `start_stream` →
`write(chunk)`* → `end()`. A `HEAD` request gets the headers (with the real `Content-Length`) and no body.

Header order is fixed, and every response starts with `HTTP/1.1` even for an HTTP/1.0 client:

```
send():                                  start_stream():
HTTP/1.1 <status> <reason>               HTTP/1.1 <status> <reason>
Content-Type: <type>                     Content-Type: <type>
Content-Length: <bytes>                  Transfer-Encoding: chunked        (HTTP/1.1 only)
                                         Cache-Control: no-cache
then, for both:
Access-Control-Allow-Origin: <origin>    (only if server.cors-origin is set)
Vary: Origin                             (only if it is set and not *)
<headers added with header(), in order>
Connection: keep-alive | close
<blank line>
```
Header text is ISO-8859-1; a char above U+00FF becomes `?` (`café 中` is `caf\xe9 ?`). Reason phrases: 200 OK, 204 No Content, 400,
404, 405 Method Not Allowed, 408 Request Timeout, **413 Content Too Large**, 415, 431, 500, 503; any other status
`Status`. Error bodies are `{"error":{"message":"...","type":"invalid_request_error"}}` (`server_error` for the
500), with only `"`, `\` and controls escaped (controls as `\u00xx`, lower case).

**The writer thread.** `start_stream` starts a thread `http-writer`, and a 256-chunk bounded queue sits between it and
the producer. `write` frames the chunk (`<hex length>\r\n<bytes>\r\n`; raw bytes on HTTP/1.0) and queues it; the writer
copies chunks to the socket and flushes whenever the queue runs empty. When the queue stays full for
`write_timeout_ms` the socket is shut down (which unblocks the writer) and `write` returns an error, so the engine
stops. `end()` queues `0\r\n\r\n` and waits for the writer, also at most `write_timeout_ms`.

Worked example (`GET /stream`, the stub of §11.8, bytes of `rust/fixtures/server/104-stream.resp`):

```
f\r\ndata: {"n":1}\n\n\r\n          chunk of 0x0f = 15 bytes
12\r\ndata: héllo ✓\n\n\r\n        0x12 = 18 bytes (é is 2, ✓ is 3 bytes of UTF-8)
e\r\ndata: [DONE]\n\n\r\n          0x0e = 14 bytes (an empty write("") queues nothing)
0\r\n\r\n
```

## 11.5 The disconnect probe

📐 After the request body is read, the socket is idle inbound, so a thread (`http-probe`) blocks in `peek` on a
clone of the socket. It returns 0 (or an error) as soon as the client closes, **also when it merely shut down its
sending side**, and then the request's [`CancelFlag`](#116-the-handler-interface-for-sv2) turns true. The same flag
turns true when a write to the client fails or times out. This covers non-streaming requests (nothing is written
until the end) and streams before the first failed write.

A byte that arrives instead is the first byte of the next (pipelined) request: the probe ends and does **not** look
for EOF again (so a client that pipelines and then closes is noticed only by the next probe). Java reads the byte and
pushes it back with `mark/reset`; Rust only *peeks* it, so nothing needs pushing back. If the buffered input already
holds the next request when the probe would start, no thread is started at all. After the response the probe becomes
the **keep-alive idle timer**: a read timeout ends it (the connection closes silently), a byte starts the next
request. `server.read-timeout-ms = 0` means idle connections stay forever.

## 11.6 The handler interface (for SV2)

```rust
pub trait Handler: Send + Sync + 'static {
    fn handle(&self, req: &Request, res: &mut Response) -> Result<(), HandlerError>;   // closures work too
}
pub struct Request { method, target /* as sent */, path /* before ? */, query: Option<String>,
                     headers: Headers /* lower-case names */, body: Vec<u8>, http10: bool, cancel: CancelFlag }
```

* `Request::cancel` (`CancelFlag`, cheap to clone, `is_set()`) replaces `Request.clientGone()` / the engine's
  `BooleanSupplier`: hand a clone to the engine, which polls it between prefill chunks and before every token.
  `Response::cancel_flag()` is the same flag.
* `HandlerError::Io` after the response started = the client went away (silent close); anything else is logged, and
  becomes a 500 if nothing was sent. A panic in a handler is caught and treated like `Failed` (Java catches every
  `Exception`).
* Misuse (`header`/`send`/`start_stream` after the response started, `write` without a stream) panics, as Java throws
  `IllegalStateException`.
* For handlers that prefer data over calls: `RouteHandler::route(&Request, cors) -> Reply` with `Reply::Full {..}` or
  `Reply::Stream { body: FnOnce(&mut Response, &CancelFlag) }`, wrapped in `Routes(..)`.
* `Options::from_settings(&Settings)` builds the limits from the `server.*` keys; `Options::new` checks them with
  Java's message. `error_json(kind, message)` and `reason(status)` are public for the API layer.
* `web_ui::HTML` is `WebUi.HTML`. It is **not copied**: `build.rs` reads the text block out of `WebUi.java`
  (indentation removal, the closing-delimiter rule, the `\\` escape) into `OUT_DIR`, and `include_str!` embeds that.
  The differential test shows the served page equal to the one Java serves, byte for byte.

## 11.7 What differs from Java

| Java | Rust | Why / effect |
|---|---|---|
| virtual thread per connection | OS thread per connection (`http-conn`), plus `http-probe` per in-flight request and `http-writer` per stream | no virtual threads; capped by `max-connections`, 2 MiB of address space each |
| `ServerSocket.close()` ends `accept` | connect-to-self wake-up | std cannot interrupt a blocked `accept` |
| `shutdownNow()` interrupts connection threads | `close()` shuts every open socket down | same effect: blocked reads return |
| probe: `read` + `mark/reset` | `peek` | the byte stays in the kernel buffer |
| `abort()` after a failed stream races the writer thread (the client may or may not get the chunks already produced) | `cut_off()`: queued chunks are delivered first, then the connection drops without the terminator | deterministic bytes; a stalled client is still cut after the write timeout |
| `Request.path` = whole target | `target` is the whole target, `path` the part before `?`, `query` the rest | ApiServer strips the query itself; the server's own 404 prints the whole target as Java does |
| `bodyText()` | `body_text()`, `String::from_utf8_lossy` | replacement of malformed UTF-8 may differ in rare sequences |
| `Request.headers: Map` | `Headers` (ordered `Vec`, `get(lower_case_name)`) | same order and last-wins semantics |
| cancellation only through the probe | the flag is also set when a write fails, times out or the stream is aborted | the engine stops sooner; nothing on the wire changes |
| `Thread.interrupt` handling | none | docs/30 §30.6 |

## 11.8 How it is checked

`cargo test -p jllm-server` (7 unit, 24 connection, 1 differential test).

* `tests/connection.rs` re-expresses the connection cases of `ServerTest.java` that need no model: keep-alive (two
  requests on one connection), pipelining, the idle keep-alive timeout (closes silently after the read timeout), the
  trickling 408, a stalled body, `server.max-body-bytes` (413, exactly the limit passes, the `7fffffffffffffff`
  chunk), HTTP/1.0 (no keep-alive, no chunking), disconnect detection for a stream, a non-streaming request and a
  half-close (generation stops within a few tokens), the stalled streaming client (dropped after the write timeout,
  the generation's `write` fails, the next request is served), the connection cap (a third client gets no answer until
  a permit frees up), 404 / 405 / `OPTIONS` with `server.cors-origin` unset, `*` and an origin, HEAD, 100-continue, a
  failing handler (500, connection survives) and a failing stream (cut off without the terminator).
* `tests/differential.rs`: **110 raw-socket cases** (`rust/fixtures/server/NNN-name.case`: a config name and the
  steps `send`, `repeat`, `sleep`, `halfclose`) were played against the **Java 21 `HttpServer`** (copy of
  `HttpServer.java` and `WebUi.java` compiled in the scratchpad with a stub handler; the harness stays out of the repo)
  and the full response bytes recorded in `NNN-name.resp`. The test plays the same steps against the Rust server with
  the equivalent stub (`tests/common/mod.rs`) and asserts byte equality. The Java server writes no `Date` header, so
  nothing is normalised. The cases cover: GET/HEAD/POST, query strings, Latin-1 bytes in paths and headers, messy
  headers (no colon, empty name, tabs, duplicates), pipelining (including `Connection: close` in the first),
  HTTP/1.0 / 1.2 / 2.0 / version-less, every malformed request line, empty and partial requests, every
  `Content-Length` and chunked failure, `Expect`, 431 for a long line, a long request line and too many headers,
  trickled and stalled requests (408 and silent close), idle close, `OPTIONS` under the three CORS configs, errors
  under CORS, streams (chunked, HTTP/1.0, HEAD, failing, ended-then-failing), a handler that throws or answers nothing,
  and the web page. Configs: read timeout 400 ms, write timeout 1000 ms, 16 connections, 1024 body bytes.
  Regenerating needs only the two Java files and the stub; the `.resp` files were identical across two recordings.
  The first run of the Rust server matched 108 of 110; the two misses were the failed-stream race of the table above.

## 11.9 Not done

* `ApiServer` and the routes (SV2), `ImageHttp`, `VideoHttp`, `AudioRoutes`: not here; the crate's dependencies are
  `jllm-base` only until SV2 adds the engine and media crates.
* No TLS, no HTTP/2, no `Connection: Upgrade`, as in Java.
* No thread reuse: one `thread::spawn` per connection, per in-flight request (probe) and per stream (writer). At a
  few microseconds each this is below the cost of a chat request; a small pool would be a drop-in change if
  profiling ever shows it.
* The write timeout is the producer-side timeout of Java (a blocked `write_all` is only released by the shutdown); there
  is no `SO_SNDTIMEO` on the socket.
* Non-Linux platforms were not run: `peek` with a read timeout is expected to behave the same on macOS.
