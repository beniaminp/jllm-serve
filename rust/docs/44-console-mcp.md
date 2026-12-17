# 44 Console MCP client: stdio, Streamable HTTP and legacy SSE transports

This chapter covers work package **W5** of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages): the
port of `jllm-web`'s `web/mcp` package (`McpManager`, `McpTransport`, `StdioTransport`, `HttpTransport`,
`SseTransport`) and the MCP half of `ToolsController` / `ToolRegistry`. An MCP server is an external programme that
offers tools over JSON-RPC 2.0; the console connects to the configured servers, namespaces their tools, lists them
beside the built-in tools of [41 Console tools](41-console-tools.md), and lets the model call them through the chat
loop of [39 Console chat](39-console-chat.md). The settings file and the built-in tools are W4; the media model
controllers and the front end are W6 / W7.

| | | where |
|---|---|---|
| [44.1](#441-in-plain-words) | the story: three delivery men, one order book | |
| [44.2](#442-modules-routes-and-configuration) | modules, `ConsoleState`, routes, `mcpServers` file shape | `crates/jllm-server/src/console/` |
| [44.3](#443-json-rpc-in-plain-message-layouts) | messages, ids, pending requests, server requests, notifications, a worked handshake | `console/mcp_transport.rs` |
| [44.4](#444-the-three-transports) | stdio child, Streamable HTTP with sessions, legacy SSE endpoint event | `mcp_stdio.rs`, `mcp_http.rs`, `mcp_sse.rs` |
| [44.5](#445-the-manager-lifecycle-names-and-secrets) | states, validation, type inference, masking, namespacing, refresh, reconnect | `console/mcp.rs`, `routes.rs` |
| [44.6](#446-media-parts-and-structured-content) | how MCP result parts (text, image, audio, resource) reach the model | `console/mcp.rs` |
| [44.7](#447-mapping-from-java) | class-by-class translation table | |
| [44.8](#448-what-differs-from-java-and-why) | ureq, threads, child termination and small differences | |
| [44.9](#449-how-it-is-checked) | unit tests, stub stdio/HTTP/SSE servers and the console HTTP suite | `tests/console_mcp.rs` |
| [44.10](#4410-what-is-left) | W6/W7 and the remaining edges | |

---

## 44.1 In plain words

🧸 The console owns a **tool box**. Some tools it makes itself (calculator, web search, image generation), and it
can also borrow other people's boxes. Each borrowed box lives somewhere else and speaks through one of three
**delivery men**:

* **stdio** — the console starts the box as a child programme and talks to it through its mouth (stdin) and ears
  (stdout), one JSON order per line. If the programme stops, the delivery man reports the exit status and the last
  few lines it complained about.
* **Streamable HTTP** — every order is posted to the same URL. The box answers with a small parcel (JSON) or with a
  stream of notes (SSE) that carries the answer after a progress note. The first conversation hands the console a
  **claim ticket** (`Mcp-Session-Id`) and chooses a **language edition** (`MCP-Protocol-Version`), and both go on
  every later parcel.
* **legacy SSE** — the console opens one long phone call (GET). The first message on the call says the **post
  office address** where orders must be dropped (`endpoint` event); every answer comes back on the same call.

Before any order is placed, every box gets the same **introduction** (the JSON-RPC `initialize` request), says who
it is and what edition it speaks, and receives a short "we have met" notice (`notifications/initialized`). Then the
console asks for its **menu** (`tools/list`, possibly in pages with a cursor) and writes each dish into its own
book as `<server>__<tool>` — a name no two tools may share. A server may ring a bell later
(`notifications/tools/list_changed`) and the menu is fetched again. If a box was already opened and its number is
saved in the settings, the console can **redial** (`reconnect`) or cross it out. Secrets in the server settings
(`env` and `headers`) are shown as bullets to the browser (`••••••`), and if the page sends the bullets back the
stored value is kept.

When the model asks for a borrowed tool, the console posts one `tools/call`; text, resource text, placeholders for
pictures/sounds and structured JSON come back as the text the model reads.

## 44.2 Modules, routes and configuration

📐 The new modules live beside the console services:

| module | Java origin | role |
|---|---|---|
| `console/mcp_transport.rs` | `McpTransport.java` | JSON-RPC 2.0 transport base: ids, pending requests, `request`/`notify`, `dispatch`, server answers, closed state, Java-style line reader (`JavaLines`), last-stderr tail |
| `console/mcp_stdio.rs` | `StdioTransport.java` | child process, stdin/stdout newline JSON-RPC, stderr log and last 3 lines, close/kill steps |
| `console/mcp_http.rs` | `HttpTransport.java` | Streamable HTTP: POST, JSON or event-stream response, session and protocol-version headers, DELETE on close |
| `console/mcp_sse.rs` | `SseTransport.java` | legacy HTTP+SSE: GET event stream, endpoint resolution, POST to the endpoint |
| `console/mcp.rs` | `McpManager.java` | connection table, `start`/`put`/`remove`/`reconnect`, validation, type inference, redaction, tool names, `contentText`, `McpTool` |
| `console/routes.rs` (extended) | `ToolsController.java` (MCP routes) | `/api/tools/mcp*`, live `servers` in `GET /api/tools` |
| `console/builtin_registry.rs` (extended) | `ToolRegistry.java` (MCP half) | appends `mcp.tools()` to `available()` and `describe()` |
| `console/mod.rs` | Spring beans / `DisposableBean` | `ConsoleState.mcp`, `ConsoleServer::mcp()`, start on construction, shutdown on drop |
| `src/bin/fake_mcp_server.rs` | `src/test/resources/mcp/FakeMcpServer.java` | test helper stdio server (not part of the console) |

`ConsoleState` gains `pub mcp: Arc<McpManager>`. `ConsoleServer::with_managers` builds the manager from the same
`ToolsConfig`, passes it to `BuiltinToolRegistry`, calls `state.mcp.start()` (Java's `ApplicationReadyEvent`) and
shuts it down in `Drop` (`DisposableBean.destroy`). Tests can reach it through `ConsoleServer::mcp()`.

**Routes** (behind the W1 API-key filter like every `/api/*` route):

| method and path | behaviour |
|---|---|
| `GET /api/tools` | unchanged overview, but `servers` now holds `McpManager.ServerView` values of every configured server in `mcpServers` order |
| `POST /api/tools/mcp` | body `{"mcpServers":{"name":{...}}}` or `{"name":{...}}`; validates and connects each entry in order, persists it, returns the list of `ServerView`; errors `{"error":"..."}` 400: `no servers given`, `NAME: the entry must be an object`, validation messages below |
| `POST /api/tools/mcp/{name}/reconnect` | disconnect + connect synchronously, returns `ServerView`; 404 `no MCP server NAME` |
| `POST /api/tools/mcp/{name}/enabled` | reads the stored entry (404 if absent/empty), removes `disabled` when body `{"enabled":true}` else sets `disabled:true`, calls `put` and returns `ServerView` |
| `DELETE /api/tools/mcp/{name}` | disconnects, removes from the manager and the tools file; returns `{"removed":"name"}`; 404 `no MCP server NAME` |

`ServerView` JSON keys in Java record order:

```json
{"name":"fake","type":"stdio",
 "config":{"command":"npx","args":["-y","srv"],"env":{"TOKEN":"••••••"}},
 "state":"CONNECTED","error":null,"serverName":"fake","serverVersion":"0.1",
 "instructions":"for tests",
 "tools":[{"name":"echo","function":"fake__echo","description":"Echo the text",
           "inputSchema":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}}],
 "connectedAt":1797490000000}
```

`state` is `DISABLED`, `CONNECTING`, `CONNECTED` or `FAILED`. `error` is `null` or the failure message; a server
whose transport has gone away while still marked `CONNECTED` is reported as `FAILED` with the transport's close
reason, without mutating the stored state. `connectedAt` is `System.currentTimeMillis()` at the end of a successful
connection (0 before that). `type` is the inferred/declared transport type.

**Configuration file.** `jllm.web.tools-file` (`jllm-web-tools.json`) already held `mcpServers` from W4, in the
Claude Desktop / Cursor shape:

```json
{
  "search": {"provider": "auto", "searxngUrl": "", "braveApiKey": "", "maxResults": 5},
  "fetch": {"allowPrivateAddresses": false, "maxChars": 8000},
  "agent": {"maxRounds": 6, "maxResultChars": 8000, "timeoutSeconds": 60},
  "disabledBuiltins": [],
  "mcpServers": {
    "files": {"command": "npx", "args": ["-y", "server-filesystem", "/tmp"]},
    "remote": {"type": "http", "url": "https://example.test/mcp", "headers": {"Authorization": "Bearer ..."}},
    "old": {"url": "https://example.test/sse"},
    "off": {"command": "uvx", "args": ["tool"], "disabled": true}
  }
}
```

`ToolsConfig::put_mcp_server` / `remove_mcp_server` write the file atomically through `<name>.tmp` with Java's
two-space `pretty` layout (a scalar-only array stays on one line). `type` (or `transport`) is optional:

* explicit `streamable-http`, `streamablehttp` or `streamable_http` (case-insensitive) → `http`;
* any other non-empty type is used as written (validation accepts only `stdio`, `http`, `sse`);
* empty type: a non-blank `command` → `stdio`; otherwise a `url` whose part before `?`/`#` ends in `/sse` → `sse`;
  else `http`.

Names must match `[A-Za-z0-9_-]{1,32}` (`server names are 1 to 32 letters, digits, '_' or '-'`). A `stdio` entry
needs a non-blank `command` (`NAME: a stdio server needs a "command"`); an `http`/`sse` entry needs a URL matching
`(?i)https?://.+` (`NAME: "url" must be an http(s) URL`); anything else is `NAME: type must be stdio, http or sse`.

**Secrets.** `env` and `headers` values are masked in every `ServerView.config`: an empty `String.valueOf(v)`
(`""`) stays `""`; any other value (including numbers, booleans and `null` → `"null"`) becomes `••••••`. When
`POST /api/tools/mcp` or `enabled` stores an entry and the new `env`/`headers` map contains `••••••` for a key the
previously stored entry had, the previously stored value is written back. `PUT /api/tools/settings` keeps
`mcpServers` untouched.

## 44.3 JSON-RPC in plain: message layouts

📐 Every transport shares `McpTransport`: it numbers requests from 1 with an `AtomicU64`, puts a pending slot in a
map keyed by id, calls `send(message, id)`, and waits on a condition variable until a response, a timeout or a
connection close arrives. `id` is the request id, or `-1` for notifications and replies to server requests.

| message | JSON (key order as written) |
|---|---|
| request | `{"jsonrpc":"2.0","id":7,"method":"tools/list","params":{}}` |
| request without params | `{"jsonrpc":"2.0","id":8,"method":"nope"}` |
| notification | `{"jsonrpc":"2.0","method":"notifications/initialized"}` |
| success response | `{"jsonrpc":"2.0","id":7,"result":{"tools":[...]}}` |
| error response | `{"jsonrpc":"2.0","id":7,"error":{"code":-32601,"message":"no nope"}}` |
| client reply to server request | `{"jsonrpc":"2.0","id":<same id>,"result":{...}}` or `error` |

`request` (`request(method, params, timeout)` in Rust, `Duration` in Java) builds the request object with
`jsonrpc`, `id`, `method`, optional `params` (omitted when null), sends it, and waits:

* before sending, a closed transport gives `connection closed: <reason>`;
* a response `result` that is an object is returned; a missing/non-object result is `{}`;
* a response `error` object gives `McpError::Rpc { code: Json.num(code,0), message: Json.str(message,"error") }`
  (Java `RpcException`, an `IOException`);
* timeout gives `<method>: no answer within <timeout.toSeconds()> s` (integer seconds, truncated like Java);
* a connection close while waiting completes the pending slot with the close error, which `request` rethrows
  directly rather than wrapping it in `connection closed:`.

`notify(method, params)` sends the same object without `id` or pending slot. `dispatch(msg)` accepts one message or
a JSON array batch:

1. **Response** (`method` absent, `id` a number): complete the pending request with that id (strings are ignored,
   as `id instanceof Number` in Java).
2. **Request from the server** (`method` present, `id` present and not JSON null): answer immediately:

   | method | result / error |
   |---|---|
   | `ping` | `result: {}` |
   | `roots/list` | `result: {"roots":[]}` |
   | anything else | `error: {"code":-32601,"message":"method not supported by jllm-web: <method>"}` |

3. **Notification** (`method` present, no id): call the listener with the method name. The manager refreshes the
   tool list asynchronously on `notifications/tools/list_changed`.

The reader is `JavaLines`: Java `BufferedReader.readLine` ends a line at `\n`, `\r` or `\r\n`, and decodes invalid
UTF-8 with U+FFFD; the Rust helper does the same for stdio, Streamable HTTP event streams and SSE event streams.

Worked handshake against the test fake server (ids assigned by the client; the server's own ping id is a string and
does not match a pending request):

```
C -> {"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"jllm-web","version":"1.0"}}}
S -> {"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-06-18","capabilities":{"tools":{}},"serverInfo":{"name":"fake","version":"0.1"},"instructions":"for tests"}}
C -> {"jsonrpc":"2.0","method":"notifications/initialized"}
C -> {"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}
S -> {"jsonrpc":"2.0","id":"srv-1","method":"ping"}
C -> {"jsonrpc":"2.0","id":"srv-1","result":{}}
S -> {"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"echo","description":"Echo the text","inputSchema":{...}},{"name":"fail",...}]}}
C -> {"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"echo","arguments":{"text":"hi"}}}
S -> {"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"echo: hi"}]}}
```

The client ignores the server's unknown-id/string ping as a pending response and answers it as a server request;
the fake server ignores the answer. The `initialize` params omit nothing (always all three keys), while
`notifications/initialized` has no `params`.

## 44.4 The three transports

### stdio child process

`StdioTransport::new(name, command, args, env, cwd)`:

* On Windows a command not ending in `.exe` is run through `cmd /c` (npx/uvx are `.cmd` scripts there); on Unix the
  command is executed directly.
* `env` is added on top of the inherited environment (`ProcessBuilder.environment().putAll`); `cwd` is used when it
  is present and not blank (`String.isBlank`).
* stdin/stdout/stderr are pipes. Failure to start is `cannot start '<command>': <os error>`.
* One thread reads stdout line by line (blank lines skipped, non-JSON logged as `[mcp NAME] (not JSON-RPC) LINE`
  and skipped, otherwise `dispatch`); one reads stderr, logs `[mcp NAME] LINE` and keeps the last three non-blank
  lines that do not start with `npm notice` or `npm warn` (stripped).
* `send` checks the child is alive (`the server process is not running` if not), then writes compact JSON plus
  `\n` and flushes, under a send lock so concurrent requests do not interleave.
* `close` (also run by `Drop` if not already closed) closes stdin — the polite EOF exit — waits up to 2 s for the
  child to exit, kills it and waits up to 3 s if needed, then marks the transport closed with `closed`.
* When stdout reaches EOF the reader waits for the exit status and closes the transport with
  `the server process exited with status <code>[: <last stderr lines joined by " | ">]` (status omitted if
  unavailable). Pending requests fail with that reason.
* `lastErrors` is a three-line deque; the exit message joins the lines with ` | ` in Java.

### Streamable HTTP

`HttpTransport::new(url, headers)` stores the base URL, custom headers (sent in insertion order), a `session` and a
`protocolVersion` (both set later).

`send(message, id)` makes one `POST` with:

```
Content-Type: application/json
Accept: application/json, text/event-stream
<custom headers, in map order>
Mcp-Session-Id: <session>              (when known)
MCP-Protocol-Version: <version>        (when known; set by the manager from initialize's protocolVersion)
```

Timeout is 10 minutes, connect timeout 15 seconds, redirects followed (normal, up to 10). After headers arrive the
session is updated from any `Mcp-Session-Id` response header (including error responses). Then:

* `202` or `204`: no body, success (notifications normally get this);
* `>= 400`: read at most 2000 bytes and fail with
  `HTTP <status>[ (check the server's authorization header)] [ (session expired: reconnect)]: <body.strip()>`; the
  first hint is for 401/403, the second for 404 when a session was known, and the body part is omitted when blank;
* `Content-Type` starts with `text/event-stream`: read events until the response to `id` arrives. Lines are `data:`
  payloads joined by `\n`; an empty line dispatches the accumulated data (ignoring non-`data:` lines); after a
  message that is an object with numeric `id == id` and no `method` the function returns (the server may close the
  stream right after); leftover data at EOF is dispatched;
* otherwise read the whole body and, if not blank, parse and dispatch it.

`close()` sends a best-effort `DELETE` with the session header (5 second timeout) when a session exists, then marks
the transport closed with `closed`.

Worked example of the Java test server: `initialize` answers JSON and sets `Mcp-Session-Id: s-42`; the notification
gets `202`; `tools/list` carries `Mcp-Session-Id: s-42` (and in the manager `MCP-Protocol-Version: 2025-06-18`) and
returns `{"tools":[{"name":"add","inputSchema":{"type":"object"}}]}`; `tools/call` answers:

```
HTTP/1.1 200 OK
Content-Type: text/event-stream

event: message
data: {"jsonrpc":"2.0","method":"notifications/progress"}

data: {"jsonrpc":"2.0","id":4,"result":{"content":[{"type":"text","text":"3"}]}}

```

The progress event is a notification (no id, ignored by the request wait); the second data line completes id 4
and ends `read_events`, even if more of the stream follows.

### Legacy SSE

`SseTransport::new(url, headers)` opens a long-lived `GET` with `Accept: text/event-stream` and the custom headers.
A non-200 status fails with `HTTP <status> from <url>`. The body is read on a thread named `mcp-sse`:

* lines are accumulated per event; `event:` sets the event name (default `message`), `data:` lines are joined with
  `\n` after Java's `stripLeading()` on the value after `data:`;
* an empty line flushes: if the event name is `endpoint`, the accumulated data (stripped) is resolved against the
  request URL with `URI.resolve` and completes the endpoint future; otherwise the data is parsed as JSON-RPC and
  dispatched (parse errors ignored);
* at EOF the transport is closed with `the server closed the event stream`; a read error closes it with the error
  text.

The constructor waits up to 15 seconds for the endpoint event. If none arrives it closes the transport and fails
with `the server sent no endpoint event (is this an SSE MCP server? try the http type)`.

`send` POSTs compact JSON to the endpoint with `Content-Type: application/json` and the custom headers (no `Accept`),
timeout 60 seconds; status `>= 400` fails with `HTTP <status>: <body>`. The response body is ignored because every
answer arrives on the GET stream. `close()` shuts the HTTP connection down (unblocking the reader) and marks the
transport closed with `closed`.

Worked endpoint resolution (same rules as `java.net.URI.resolve` for the forms MCP uses):
`http://127.0.0.1:9/sse` + `/messages?sessionId=abc` → `http://127.0.0.1:9/messages?sessionId=abc`;
`http://host/api/sse` + `msg` → `http://host/api/msg`; `//other/x` keeps the scheme; an absolute URL wins.

## 44.5 The manager: lifecycle, names and secrets

📐 `McpManager` is a `ToolsConfig` plus an insertion-ordered `IndexMap<String, Arc<Connection>>`. Each `Connection`
holds its name, configuration and a mutex-protected inner state (`state`, `error`, `transport`, server name/version,
instructions, tools, connectedAt). A connection has at most one transport.

**Connect** (used by `start`, `put` unless disabled, and `reconnect`):

1. `state = CONNECTING`, `error = null`.
2. `open` builds the transport from the entry type (headers/args/env converted with Java `String.valueOf`).
3. Store the transport on the connection; send `initialize` with the W5 constants (`PROTOCOL_VERSION = "2025-06-18"`,
   client `jllm-web` `1.0`, timeout 60 s); read `protocolVersion` (default `2025-06-18`), call
   `setProtocolVersion` (only Streamable HTTP uses it), read `serverInfo.name`, `serverInfo.version` and
   `instructions` (empty defaults).
4. Send `notifications/initialized`; install the notification listener; call `tools/list` (30 s timeout per page).
5. Set `tools`, `connectedAt`, `state = CONNECTED`, log
   `MCP server NAME connected (SERVER VERSION, N tools)`.
6. On any error: set `state = FAILED` and `error` to the error message, log `MCP server NAME: MESSAGE`, close the
   transport if one was opened and clear the connection's transport.

**Start** (`ConsoleServer::with_managers`): every entry of `mcpServers` gets a connection in file order; non-disabled
servers connect on a thread named `mcp-connect-<name>` (virtual threads in Java), while disabled entries stay
`DISABLED` until enabled/reconnected. `PUT /api/tools/mcp` connects synchronously, as Java's controller does, so
`POST` returns the final `CONNECTED`/`FAILED` view (the WebApiTest ghost server returns `FAILED` immediately).

**Remove / reconnect / disable**: `remove` takes the connection out of the map (404 if absent), disconnects it
(clears tools, state `DISABLED`, closes the transport) and removes the file entry. `reconnect` disconnects and
connects the same connection again even if the stored entry has `disabled:true`, matching Java. `PUT` replaces the
connection: disconnect old, insert new, connect new unless disabled. `enabled` edits the stored entry and goes
through `put`, so disabling closes the old transport and creates a `DISABLED` view with no tools.

**Tools.** `tools/list` results are collected across pages: `params` is `{}` first and `{"cursor": C}` while
`nextCursor` is a non-empty string. A tool without a name is skipped. The function name is
`<prefix>__<sanitized tool name>`:

* prefix and tool name replace every character outside `[A-Za-z0-9_-]` by `_` — a server named `my srv!` has prefix
  `my_srv_`;
* the function is cut to the first 64 characters;
* if it collides with an earlier function (duplicate tool name or truncation), it becomes
  `first 60 characters + "_" + counter`, starting at 2, repeating if that also collides (Java's
  `Math.min(fn.length(), 60) + "_" + i` loop).
* A missing `inputSchema` becomes `{"type":"object","properties":{}}`.

| server | tool | function |
|---|---|---|
| `my srv!` | `a.b` | `my_srv___a_b` |
| `my srv!` | `a.b` (again) | `my_srv___a_b_2` |
| `my srv!` | `x!y` | `my_srv___x_y` |
| `my srv!` | 70 × `a` | first 64 characters of `my_srv___aaa…` |
| `my srv!` | 69 × `a` + `b` | same first 64 → first 60 + `_2` (62 chars) |

Each live tool implements the W4 `Tool` seam: `name` = function, `description` = description (or the raw tool name
when the description is blank) plus ` (MCP server <connection name>)`, `source` = server name, `parameters` =
`inputSchema`. `BuiltinToolRegistry::available()` and `describe()` append `mcp.tools()` after the built-ins in
server/tool order, so `ToolRegistry::select` offers them to `/api/chat` and `/api/chat` runs them through the same
timeout/truncation helper as built-in tools. A tool from a connection that is not connected or whose transport is
closed is not listed. Calling a tool checks the transport again:

* no transport or closed: the model sees `MCP server NAME is not connected`;
* otherwise `tools/call` with `{"name": <raw tool name>, "arguments": {...}}`, timeout 5 minutes;
* `isError: true`: error text is `the tool reported an error` when the content text is blank, otherwise the content
  text; otherwise the content text is the successful answer.

A `notifications/tools/list_changed` notification starts a background thread that calls `tools/list` again and
replaces the connection's tools; a failure logs `[mcp NAME] refreshing tools: MESSAGE`. Updating tools needs no
registry restart because the registry reads `mcp.tools()` on every call.

**Server requests** from the server are answered on the transport (see ping / roots/list above). If the transport
can no longer send the reply the error is ignored, as Java's `catch (IOException ignored)`.

## 44.6 Media parts and structured content

📐 MCP `tools/call` results can carry text and media parts. Java's `contentText` turns them into text for the model:

| part `type` | text produced |
|---|---|
| `text` (the default when `type` is missing or not a string) | `text` field, default `""` |
| `image` | `[image: <mimeType>, not shown]` |
| `audio` | `[audio: <mimeType>, not shown]` |
| `resource` | the resource's `text` if it is a string, else `[resource <uri>]` |
| `resource_link` | `[<name or "resource">: <uri>]` |
| any other string type | nothing |

Non-empty pieces are joined with `\n`. If the resulting text is empty and `structuredContent` is present and not
JSON null, the compact JSON of `structuredContent` is returned instead. Binary `data` of image/audio parts is never
inlined (the model only sees the placeholder), exactly as Java.

Worked example (the Java `contentText` test):

```json
{"content":[
  {"type":"text","text":"a"},
  {"type":"image","mimeType":"image/png","data":"..."},
  {"type":"resource","resource":{"uri":"x://y","text":"res"}}
]}
```

gives `a\n[image: image/png, not shown]\nres`. A result with only `{"structuredContent":{"a":1}}` gives `{"a":1}`.

The console's own media tools (`describe_image`, `generate_image`, `edit_image`, `generate_video`,
`transcribe_audio`, `speak`) were already ported in W4 ([41](41-console-tools.md)); W5 adds no media controller or
service change. The only media-related MCP support in Java is this result-part handling plus the generic
`image`/`audio`/`resource` JSON-RPC content; no W6 media files were touched.

## 44.7 Mapping from Java

| Java | Rust | notes |
|---|---|---|
| `web/mcp/McpTransport.java` | `console/mcp_transport.rs` | `McpError::Rpc` = `RpcException`; pending `Condvar`; `dispatch`; `JavaLines` = `BufferedReader.readLine`; `TailLines` = `lastErrors` |
| `web/mcp/StdioTransport.java` | `console/mcp_stdio.rs` | command line / Windows `cmd /c`, env/cwd, stdout/stderr threads, close waits, exit message |
| `web/mcp/HttpTransport.java` | `console/mcp_http.rs` | ureq POST, session/protocol headers, status errors, JSON or SSE answer, DELETE close |
| `web/mcp/SseTransport.java` | `console/mcp_sse.rs` | GET stream, `endpoint` event and `URI.resolve`, POST, stream close handling |
| `web/mcp/McpManager.java` | `console/mcp.rs` | `State`, `ToolInfo`, `ServerView`, `Connection`, `start`/`list`/`get`/`put`/`remove`/`reconnect`/`tools`/`shutdown`, `validate`, `type`, `redact`, `listTools`, `contentText`, `McpTool` |
| `web/api/ToolsController.java` | `console/routes.rs` | `servers` overview, `POST /api/tools/mcp` with deep-copied entries, `/reconnect`, `/enabled`, `DELETE` |
| `web/tools/ToolRegistry.java` (MCP half) | `console/builtin_registry.rs` | MCP tools appended after built-ins; `select`/`find` inherited |
| `web/tools/ToolsConfig.java` | `console/tools.rs` | `mcpServers`, `putMcpServer`, `removeMcpServer`, `pretty` already W4; MCP manager uses them |
| `src/test/resources/mcp/FakeMcpServer.java` | `src/bin/fake_mcp_server.rs` | same two tools, server ping, optional `--refresh-test` mode that lists a third tool after a notification |
| `McpTransportTest.java` | `tests/console_mcp.rs` + unit tests in `mcp.rs` | stdio, HTTP, config shapes, content text, collisions, routes, chat loop |

## 44.8 What differs from Java and why

* **HTTP client.** Java uses one static `java.net.http.HttpClient` (`connectTimeout 15 s`, `Redirect.NORMAL`). Rust
  uses `ureq` from W4 with `http_status_as_error(false)`, connect timeout 15 seconds and redirects up to 10; the
  manager creates an agent per request (and a dedicated agent for the legacy SSE GET so `shutdown()` can interrupt
  its blocked reader on close). ureq is HTTP/1.1 and reuses connections only while an agent lives; Java's client may
  negotiate HTTP/2 and pool connections across requests. Headers, bodies, timeouts, status messages and event-stream
  parsing are the same.
* **Threads.** Java uses virtual threads for connects, reader loops and tool refreshes. Rust uses OS threads with
  the same names (`mcp-connect-<name>`, `mcp-<name>-out`, `mcp-<name>-err`, `mcp-sse`); names are sanitized before
  `thread::Builder` because a hand-edited file can contain any character. A connect error or exit is reported
  through the same `closed` state, and a notification listener reads the connection's current transport instead of
  holding a strong `Arc` to it (avoids an `Arc` cycle when a server is removed).
* **Stdio termination.** Java waits 2 s after closing stdin, destroys descendants and sends SIGTERM (`destroy`),
  waits 3 s, then SIGKILL (`destroyForcibly`). Rust's safe `Child::kill` sends SIGKILL directly after the 2 s wait;
  it does not enumerate descendants. A well-behaved MCP server exits on stdin EOF and never sees the difference; a
  process tree that ignores EOF may leave grandchildren. This is the only deliberate behavioural approximation in
  W5 (no `unsafe`, no process-group API in `std`).
* **Synchronous `request` waiting.** Java uses `CompletableFuture.get(timeout)`. Rust uses a mutex + `Condvar` per
  pending request; `closed` wakes every waiter with the close error. `dispatch` takes `&self` in both; HTTP
  responses can complete the pending slot before `request` enters its wait loop (same as Java, where the HTTP
  `send` dispatches inside `send`).
* **`ServerView` error on a dropped connection.** Both compute `FAILED` + `closedReason()` in `view()` without
  changing the connection state; the Java record serializes via Jackson with record component order, Rust builds
  the `Value::Object` in the same order.
* **Deep copy.** `POST /api/tools/mcp` copies the JSON maps recursively and arrays by cloning `Value`s; Java copies
  maps recursively and lists shallowly. Parsed JSON is immutable afterwards, so the wire result is identical.
* **JSON parsing errors in HTTP error bodies / event data.** Rust maps `jllm_base::json` errors (same messages as
  Java `Json.parse`) into transport `Io` errors; Java parse errors are runtime exceptions caught by the manager's
  `connect` or the SSE reader ignores them. The manager still stores the parse error text in `error` as Java does.
* **Logging.** MCP connection/refresh/stderr lines go through `console::log_buffer::err` (Java `System.err` is
  teed into `/api/logs` by `LogBuffer.install()`), so they appear in the console log view as they do in Java.
* **`unsafe`.** All new modules start with `#![forbid(unsafe_code)]`; child processes, HTTP and threads use the
  standard library and `ureq` only. No dependency was added to `jllm-server/Cargo.toml`.

## 44.9 How it is checked

`cargo test -p jllm-server` (147 passed, 1 ignored long-soak test in this tree; 50 lib unit tests, of which 4 are
new MCP tests, and 10 tests in `tests/console_mcp.rs`) covers:

**Unit tests** (`cargo test -p jllm-server --lib`):

* `console::mcp::tests::config_shapes_match_java` — the four `McpTransportTest.configShapes` assertions, URL
  `/sse` detection with query, validation messages for name/type/command/url, redaction with empty and non-empty
  values.
* `console::mcp::tests::content_text_matches_java` — exact Java `contentText` test plus audio, resource without
  text, resource link and `structuredContent`.
* `console::mcp::tests::list_tools_pages_names_and_resolves_collisions` — two cursor pages, sanitizing, default
  schema, 64-character cut, `_2` collision suffix, request params for both pages.
* `console::mcp_sse::tests::resolve_uri_matches_java_uri_resolve` — absolute path, relative path, query, scheme
  relative and absolute references.

**Integration tests** (`tests/console_mcp.rs`, 10 tests, using the real `ConsoleServer`, stub servers on
`127.0.0.1:0`, and the compiled helper binary `fake_mcp_server`; tests that need the helper skip with a
`SKIPPED:` line if the binary is absent):

| test | what it checks |
|---|---|
| `stdio_transport_matches_java_mcp_transport_test` | `McpTransportTest.stdio`: child process, initialize, initialized notification, `tools/list`, echo, `isError`, unknown method `RpcException` (`McpError::Rpc`) |
| `http_transport_matches_java_mcp_transport_test` | `McpTransportTest.http`: JSON `initialize` with `Mcp-Session-Id: s-42`, notification `202`, session header on later requests, JSON `tools/list`, event-stream `tools/call` with a progress notification, content `3`, DELETE on close |
| `sse_transport_matches_java_legacy_sse` | GET SSE stream, `endpoint` event with relative URL, POST with custom header and query, initialize/list/call over the stream |
| `stdio_process_exit_reports_status_and_closes_requests` | child exit status + last stderr line in the close reason; later request fails with `connection closed:` (skips without `/bin/sh`) |
| `http_transport_error_status_messages_match_java` | 401 hint and body stripping; 404 session-expired hint after initialization |
| `mcp_routes_match_java_web_api_test_and_lifecycle` | `POST /api/tools/mcp` validation (`no servers given`, bad name, non-object), ghost command stored as `FAILED`, `DELETE` 404s, disabled entry masks `env` (empty/number/secret), enable connects and lists `fake__echo`/`fake__fail`, tools in `/api/tools` and `/api/tools/call` (success and `isError` tool error), masked value sent back keeps the stored secret, disable clears tools, reconnect connects a disabled server, remove disconnects and forgets the config |
| `console_server_connects_configured_mcp_servers_on_start` | a `mcpServers` entry in the tools file is connected by `ConsoleServer::new` on startup and exposed through `ConsoleServer::mcp()` |
| `mcp_start_connects_configured_servers_and_refresh_notification` | `McpManager::start` background connect; `notifications/tools/list_changed` triggered by a `tools/call` refreshes the tool list from 2 to 3 tools; `shutdown` sets `DISABLED` |
| `mcp_http_and_sse_servers_through_routes` | manager over Streamable HTTP route (`headers` masked in view, Authorization sent, session s-42, `MCP-Protocol-Version: 2025-06-18`, tool call returns `3`, DELETE sends session) and over legacy SSE with type inferred from `/sse`, call returns `over sse` |
| `mcp_tools_join_the_chat_tool_loop` | `/api/chat` with scripted model: `start.tools` offers `fake__echo`, model emits `<tool_call>` to `fake__echo`, `tool_result` is `echo: hello` from the child process, final answer streams and finishes `stop` |

Existing W4 tests were updated for the removed `WP W5` stubs: `tests/console_tools.rs` and `tests/console.rs`
now expect `POST /api/tools/mcp {}` → 400 `no servers given` and `DELETE /api/tools/mcp/ghost` → 404
`no MCP server ghost`.

Run in `rust/`:

```text
cargo build --workspace
cargo test -p jllm-server
cargo clippy -p jllm-server --all-targets
```

## 44.10 What is left

* **W6 / W7.** Media model controllers and the real media pipelines remain W6 (`/api/audio*`, `/api/video*`,
  `/v1/images*`, `/v1/videos*`, `/v1/audio*` still return explicit `Unsupported(... WP W6)` where W4/W5 did not
  wire them); W7 keeps the static front end unchanged. The MCP client itself is complete for the Java `web/mcp`
  package and works with the W4 tool registry and chat loop.
* **Grandchildren on stdio close.** As noted in 44.8, `Child::kill` does not walk the process tree (Java's
  `process.descendants()` does). Servers that exit on stdin EOF are unaffected. Fixing this without `unsafe` would
  need a small process-tree helper crate or a process-group spawn, which was not added for W5.
* **HTTP/2 and pooled connections.** ureq speaks HTTP/1.1 and a new agent is made per request; Java's static
  `HttpClient` may use HTTP/2 and keep-alive. Wire semantics (headers, status, SSE framing, redirects) match; no
  Java test depends on HTTP/2 or connection reuse.
* **Server-initiated `sampling` / `elicitation` / `roots` beyond `roots/list`.** Java answers only `ping` and
  `roots/list` and rejects everything else with `-32601`; the Rust port does the same on purpose. Notifications
  other than `tools/list_changed` are handed to the listener and ignored as in Java.
* **Windows stdio close path** is implemented (`cmd /c` for non-`.exe`) but not exercised on this machine; only macOS
  child-process tests ran. HTTPS/redirect tests use local HTTP stub servers; TLS uses the same ureq stack as W4's
  `fetch_url`.
* **No per-server tool call limit override.** Java `Tool.timeoutSeconds` defaults to the configured agent timeout
  for MCP tools; `McpTool::call`'s own `tools/call` request timeout is the Java 5 minutes, so a tool call is bounded
  first by `agent.timeoutSeconds` through `ToolRegistry::call`, exactly as Java.
