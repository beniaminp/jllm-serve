//! The console management API's error mapping (port of `web/api/ApiErrors.java`): a small JSON error body
//! `{"error":"<message>"}` with the status of the Java exception type, plus explicit `Unsupported` for the work
//! packages that later own an endpoint.
#![forbid(unsafe_code)]

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConsoleError {
    /// Java `IllegalArgumentException` -> 400.
    BadRequest(String),
    /// Java `NoSuchElementException` -> 404.
    NotFound(String),
    /// Java `IllegalStateException` -> 409.
    Conflict(String),
    /// Java `IOException` (mostly the Hub) -> 502.
    Gateway(String),
    /// `LoadedModel.UnavailableException` (a request for a model being unloaded) -> 503.
    Unavailable(String),
    /// A later work package owns this endpoint or feature -> 501.
    Unsupported(String),
    /// Anything else -> 500.
    Internal(String),
}

impl ConsoleError {
    pub fn bad_request(msg: impl Into<String>) -> Self {
        ConsoleError::BadRequest(msg.into())
    }
    pub fn not_found(msg: impl Into<String>) -> Self {
        ConsoleError::NotFound(msg.into())
    }
    pub fn conflict(msg: impl Into<String>) -> Self {
        ConsoleError::Conflict(msg.into())
    }
    pub fn gateway(msg: impl Into<String>) -> Self {
        ConsoleError::Gateway(msg.into())
    }
    pub fn unavailable(msg: impl Into<String>) -> Self {
        ConsoleError::Unavailable(msg.into())
    }
    pub fn unsupported(msg: impl Into<String>) -> Self {
        ConsoleError::Unsupported(msg.into())
    }
    pub fn internal(msg: impl Into<String>) -> Self {
        ConsoleError::Internal(msg.into())
    }

    /// The HTTP status `ApiErrors` (or the route's explicit stub) uses.
    pub fn status(&self) -> u16 {
        match self {
            ConsoleError::BadRequest(_) => 400,
            ConsoleError::NotFound(_) => 404,
            ConsoleError::Conflict(_) => 409,
            ConsoleError::Gateway(_) => 502,
            ConsoleError::Unavailable(_) => 503,
            ConsoleError::Unsupported(_) => 501,
            ConsoleError::Internal(_) => 500,
        }
    }

    pub fn message(&self) -> &str {
        match self {
            ConsoleError::BadRequest(m)
            | ConsoleError::NotFound(m)
            | ConsoleError::Conflict(m)
            | ConsoleError::Gateway(m)
            | ConsoleError::Unavailable(m)
            | ConsoleError::Unsupported(m)
            | ConsoleError::Internal(m) => m,
        }
    }
}

impl fmt::Display for ConsoleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for ConsoleError {}

impl From<jllm_base::Error> for ConsoleError {
    fn from(e: jllm_base::Error) -> Self {
        match e {
            jllm_base::Error::InvalidArgument(m) | jllm_base::Error::Json(m) => ConsoleError::BadRequest(m),
            jllm_base::Error::Io(io) => ConsoleError::Gateway(io.to_string()),
            jllm_base::Error::Unsupported(m) => ConsoleError::Unsupported(m),
            other => ConsoleError::Internal(other.to_string()),
        }
    }
}

impl From<std::io::Error> for ConsoleError {
    fn from(e: std::io::Error) -> Self {
        ConsoleError::Gateway(e.to_string())
    }
}
