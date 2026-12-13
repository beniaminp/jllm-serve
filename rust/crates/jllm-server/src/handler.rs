//! The interface between the HTTP layer and the API layer (SV2): `Handler` is Java's `HttpServer.Handler`.
//!
//! Two ways to answer:
//!
//! * implement [`Handler`] and drive the [`Response`] yourself (`send`, or `start_stream` + `write`), as the Java
//!   `ApiServer` does, or
//! * implement [`RouteHandler`], return a [`Reply`] (a complete response, or a stream whose body is a closure that
//!   gets the response and the request's cancellation flag) and wrap it in [`Routes`].

use crate::request::{CancelFlag, Request};
use crate::response::Response;
use std::fmt;
use std::io;

/// What a handler can fail with. `Io` after the response has started means the client went away: the server drops
/// the connection quietly. Anything else is logged; before the response started it becomes a 500.
#[derive(Debug)]
pub enum HandlerError {
    Io(io::Error),
    Failed(String),
}

impl fmt::Display for HandlerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HandlerError::Io(e) => write!(f, "{e}"),
            HandlerError::Failed(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for HandlerError {}

impl From<io::Error> for HandlerError {
    fn from(e: io::Error) -> Self {
        HandlerError::Io(e)
    }
}

impl From<String> for HandlerError {
    fn from(m: String) -> Self {
        HandlerError::Failed(m)
    }
}

impl From<&str> for HandlerError {
    fn from(m: &str) -> Self {
        HandlerError::Failed(m.to_string())
    }
}

/// `HttpServer.Handler`: called on the connection's thread, once per request. If it returns without having
/// started a response the server answers 404 `not found: <target>`.
pub trait Handler: Send + Sync + 'static {
    fn handle(&self, req: &Request, res: &mut Response) -> Result<(), HandlerError>;
}

impl<F> Handler for F
where
    F: Fn(&Request, &mut Response) -> Result<(), HandlerError> + Send + Sync + 'static,
{
    fn handle(&self, req: &Request, res: &mut Response) -> Result<(), HandlerError> {
        self(req, res)
    }
}

/// The body of a streamed reply: runs after the headers are sent and writes events with [`Response::write`]. The
/// flag turns true when the client goes away.
pub type StreamBody = Box<dyn FnOnce(&mut Response, &CancelFlag) -> Result<(), HandlerError> + Send>;

/// A response described as data.
pub enum Reply {
    /// A complete response.
    Full { status: u16, content_type: String, headers: Vec<(String, String)>, body: Vec<u8> },
    /// A chunked stream (SSE): the headers go out first, then `body` produces the chunks.
    Stream { status: u16, content_type: String, headers: Vec<(String, String)>, body: StreamBody },
}

impl Reply {
    pub fn full(status: u16, content_type: &str, body: impl Into<Vec<u8>>) -> Reply {
        Reply::Full { status, content_type: content_type.to_string(), headers: Vec::new(), body: body.into() }
    }

    pub fn stream(status: u16, content_type: &str, body: StreamBody) -> Reply {
        Reply::Stream { status, content_type: content_type.to_string(), headers: Vec::new(), body }
    }

    /// Adds a response header.
    pub fn with_header(mut self, name: &str, value: &str) -> Reply {
        match &mut self {
            Reply::Full { headers, .. } | Reply::Stream { headers, .. } => {
                headers.push((name.to_string(), value.to_string()));
            }
        }
        self
    }
}

/// A handler that maps a request to a [`Reply`].
pub trait RouteHandler: Send + Sync + 'static {
    /// `cors` tells whether CORS headers are configured (answer OPTIONS preflights only then, as `ApiServer` does).
    fn route(&self, req: &Request, cors: bool) -> Result<Reply, HandlerError>;
}

/// Adapter from a [`RouteHandler`] to a [`Handler`].
pub struct Routes<R: RouteHandler>(pub R);

impl<R: RouteHandler> Handler for Routes<R> {
    fn handle(&self, req: &Request, res: &mut Response) -> Result<(), HandlerError> {
        match self.0.route(req, res.cors())? {
            Reply::Full { status, content_type, headers, body } => {
                for (k, v) in &headers {
                    res.header(k, v);
                }
                res.send(status, &content_type, &body)?;
            }
            Reply::Stream { status, content_type, headers, body } => {
                for (k, v) in &headers {
                    res.header(k, v);
                }
                res.start_stream(status, &content_type)?;
                let cancel = req.cancel.clone();
                body(res, &cancel)?;
            }
        }
        Ok(())
    }
}
