//! HTTP/1.1 server, OpenAI API, media routes, web console backend.
//!
//! * SV1: the hand-written HTTP server of `server/HttpServer.java` on OS threads and the embedded web page of
//!   `server/WebUi.java` (`rust/docs/11-http-server.md`).
//! * SV2: [`api::ApiServer`], the port of `server/ApiServer.java`.
//! * SV3: [`openai`], the port of `server/OpenAiFeatures.java`.
//! * SV4: [`image_http`], [`video_http`], [`audio_routes`] and the shared [`multipart`] parser.
//!
//! See `rust/docs/18-api-server.md`.

pub mod api;
pub mod audio_routes;
pub mod console;
pub mod handler;
pub mod image_http;
mod media_common;
pub mod multipart;
pub mod openai;
pub mod options;
pub mod request;
pub mod response;
pub mod server;
mod sync;
pub mod video_http;
pub mod web_ui;

pub use api::ApiServer;
pub use console::{ConsoleError, ConsoleServer, LogBuffer, ModelManager, SettingsService, WebProperties};
pub use audio_routes::AudioRoutes;
pub use handler::{Handler, HandlerError, Reply, RouteHandler, Routes, StreamBody};
pub use image_http::ImageHttp;
pub use options::Options;
pub use request::{CancelFlag, Headers, Request};
pub use response::{error_json, reason, Response};
pub use server::HttpServer;
pub use video_http::VideoHttp;
