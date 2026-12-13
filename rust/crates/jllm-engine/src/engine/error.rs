//! The errors of the engine layer (Java: `Engine.OverloadedException`, `Admission.Abandoned`, `IllegalArgumentException`,
//! `IOException` thrown by a sink).
#![forbid(unsafe_code)]

use std::fmt;

/// What `Engine`, `SlotPool` and `Admission` can fail with.
#[derive(Debug)]
pub enum EngineError {
    /// `Engine.OverloadedException`: the engine (or every slot) stayed busy longer than the queue timeout. The API
    /// server answers 503 with an "overloaded" error.
    Overloaded(String),
    /// `Admission.Abandoned`: the client went away while the request was queued.
    Abandoned,
    /// `IllegalArgumentException`: a prompt that does not fit, a backend that cannot do what was asked.
    InvalidArgument(String),
    /// An error of the backend, a cache file, a constraint.
    Base(jllm_base::Error),
    /// A sink failed to write (the client is gone) or a file operation failed.
    Io(std::io::Error),
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineError::Overloaded(m) | EngineError::InvalidArgument(m) => f.write_str(m),
            EngineError::Abandoned => f.write_str("the client went away while the request was queued"),
            EngineError::Base(e) => write!(f, "{e}"),
            EngineError::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for EngineError {}

impl From<jllm_base::Error> for EngineError {
    fn from(e: jllm_base::Error) -> Self {
        match e {
            jllm_base::Error::Io(io) => EngineError::Io(io),
            other => EngineError::Base(other),
        }
    }
}

impl From<std::io::Error> for EngineError {
    fn from(e: std::io::Error) -> Self {
        EngineError::Io(e)
    }
}

impl EngineError {
    pub fn invalid(m: impl Into<String>) -> Self {
        EngineError::InvalidArgument(m.into())
    }
}

pub type Result<T> = std::result::Result<T, EngineError>;
