//! The `server.*` connection limits (`HttpServer.Options` in `server/HttpServer.java`).

use jllm_base::{Error, Result, Settings};

/// Connection limits (the `server.*` keys in `jllm.properties`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Options {
    /// Socket read timeout while waiting for a request or its body, 0 = none. Also bounds the whole request.
    pub read_timeout_ms: u32,
    /// How long a streaming response may wait for a client that stopped reading before the connection is dropped
    /// (the generation behind it is cancelled), 0 = forever.
    pub write_timeout_ms: u32,
    /// Simultaneous connections; further ones wait in the kernel accept queue.
    pub max_connections: u32,
    /// Largest accepted request body.
    pub max_body_bytes: u64,
    /// Value of `Access-Control-Allow-Origin`; `None` = no CORS headers at all.
    pub cors_origin: Option<String>,
}

impl Options {
    /// `new Options(...)`: the same validation and the same message as the Java record constructor. The integer
    /// parameters are Java `int`/`long` so that negative values can be rejected the same way.
    pub fn new(
        read_timeout_ms: i32,
        write_timeout_ms: i32,
        max_connections: i32,
        max_body_bytes: i64,
        cors_origin: Option<&str>,
    ) -> Result<Options> {
        if read_timeout_ms < 0 || write_timeout_ms < 0 || max_connections < 1 || max_body_bytes < 0 {
            return Err(Error::invalid(format!(
                "invalid server options: Options[readTimeoutMs={read_timeout_ms}, writeTimeoutMs={write_timeout_ms}, \
                 maxConnections={max_connections}, maxBodyBytes={max_body_bytes}, corsOrigin={}]",
                cors_origin.unwrap_or("null")
            )));
        }
        let cors_origin = cors_origin.filter(|c| !c.trim().is_empty()).map(str::to_string);
        Ok(Options {
            read_timeout_ms: read_timeout_ms as u32,
            write_timeout_ms: write_timeout_ms as u32,
            max_connections: max_connections as u32,
            // a body is read into one byte[] in Java; the limit (and its message) stays the same here
            max_body_bytes: (max_body_bytes as u64).min(i32::MAX as u64 - 8),
            cors_origin,
        })
    }

    /// `HttpServer.Options.defaults()`.
    pub fn defaults() -> Options {
        Options::new(30_000, 10_000, 256, 4 * 1024 * 1024, None).expect("valid defaults")
    }

    /// The options `Main` builds from the settings (`server.read-timeout-ms`, `server.write-timeout-ms`,
    /// `server.max-connections`, `server.max-body-bytes`, `server.cors-origin`).
    pub fn from_settings(s: &Settings) -> Result<Options> {
        Options::new(
            s.get_int("server.read-timeout-ms")?,
            s.get_int("server.write-timeout-ms")?,
            s.get_int("server.max-connections")?,
            s.get_long("server.max-body-bytes")?,
            s.opt("server.cors-origin")?,
        )
    }
}

impl Default for Options {
    fn default() -> Self {
        Options::defaults()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validation_and_clamp() {
        assert!(Options::new(-1, 0, 1, 0, None).is_err());
        assert!(Options::new(0, 0, 0, 0, None).is_err());
        let o = Options::new(0, 0, 1, i64::MAX, Some("  ")).unwrap();
        assert_eq!(o.max_body_bytes, 2_147_483_639);
        assert_eq!(o.cors_origin, None);
        let d = Options::from_settings(&Settings::defaults()).unwrap();
        assert_eq!(d, Options::defaults());
    }
}
