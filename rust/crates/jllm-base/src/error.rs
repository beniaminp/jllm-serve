//! The workspace error type.
//!
//! Java signals bad input with `IllegalArgumentException` (whose message `Main` prints before exiting with status
//! 2) and I/O trouble with `IOException`. Both map to variants here; `Display` of the argument-style variants is
//! exactly the Java message, so the CLI can print `{err}` and match the Java output.

use std::fmt;

/// Result alias used across the workspace.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Errors of the workspace. Other crates add their own types and convert into this one where they cross a crate
/// boundary (`Error::other`).
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Java `IllegalArgumentException`: a bad setting, flag or value. The message is shown to the user as is.
    #[error("{0}")]
    InvalidArgument(String),
    /// A JSON syntax error: `JSON <what> at offset <n>` (offset counted in UTF-16 units, as Java does).
    #[error("{0}")]
    Json(String),
    /// Java `IOException`.
    #[error("{0}")]
    Io(#[from] std::io::Error),
    /// A file or wire format that is damaged or not the expected one.
    #[error("{0}")]
    Format(String),
    /// Something that is not available in this build (a work package not ported yet, a missing feature).
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// A wrapped error of another crate.
    #[error("{0}")]
    Other(Box<dyn std::error::Error + Send + Sync>),
}

impl Error {
    /// `new IllegalArgumentException(msg)`.
    pub fn invalid(msg: impl Into<String>) -> Self {
        Error::InvalidArgument(msg.into())
    }

    /// A damaged-file error.
    pub fn format(msg: impl Into<String>) -> Self {
        Error::Format(msg.into())
    }

    /// Wraps any error of another crate.
    pub fn other(e: impl std::error::Error + Send + Sync + 'static) -> Self {
        Error::Other(Box::new(e))
    }

    /// The process exit status `Main` uses for this error: 2 for bad arguments and settings (as the Java CLI does),
    /// 1 for everything else.
    pub fn exit_code(&self) -> i32 {
        match self {
            Error::InvalidArgument(_) | Error::Json(_) => 2,
            _ => 1,
        }
    }
}

impl From<fmt::Error> for Error {
    fn from(e: fmt::Error) -> Self {
        Error::other(e)
    }
}
