//! HTTP/1.1 server, OpenAI API, media routes, web console backend.
//!
//! SV1 (this step): the hand-written HTTP server of `server/HttpServer.java` on OS threads, the embedded web page
//! of `server/WebUi.java`, and the [`Handler`] trait the API layer (SV2) implements. See `rust/docs/11-http-server.md`.

pub mod handler;
pub mod options;
pub mod request;
pub mod response;
pub mod server;
mod sync;
pub mod web_ui;

pub use handler::{Handler, HandlerError, Reply, RouteHandler, Routes, StreamBody};
pub use options::Options;
pub use request::{CancelFlag, Headers, Request};
pub use response::{error_json, reason, Response};
pub use server::HttpServer;
