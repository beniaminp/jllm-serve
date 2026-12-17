//! Standalone launcher for the ported web console (`crates/jllm-server/src/console`), equivalent to Java's
//! `jllm-web/run.sh` / `docker/entrypoint.sh` Spring Boot console.
//!
//! Accepts Spring Boot-style options (`--server.port`, `--server.address`, `--jllm.web.*`), relaxed `JLLM_WEB_*`
//! environment variables and `application.properties`; engine settings still layer through `jllm.properties`,
//! `$JLLM_CONFIG` and `jllm.web.settings-file` as in Java. See `rust/docs/38-release.md`.
#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use jllm_server::console::launch::{self, ConsoleConfig};

fn main() {
    // The projector opener lives in jllm-media; register it before any model loads (autoload or POST).
    jllm_media::vision::vision_context::install_loader();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "-h" || a == "--help") {
        eprintln!("{USAGE}");
        std::process::exit(0);
    }
    let config = match ConsoleConfig::from_env(&args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(e.exit_code());
        }
    };
    let shutdown = Arc::new(AtomicBool::new(false));
    {
        let flag = shutdown.clone();
        if let Err(e) = ctrlc::set_handler(move || {
            flag.store(true, Ordering::SeqCst);
        }) {
            eprintln!("cannot install signal handler: {e}");
            std::process::exit(1);
        }
    }
    jllm_server::LogBuffer::install();
    let server = match config.start() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{}", e.message());
            std::process::exit(1);
        }
    };
    jllm_server::console::log_buffer::err(launch::listening_line(&config.host, server.port()));

    // Ctrl-C / SIGTERM asks the HTTP server to stop; `serve` returns, `server` is dropped and its managers close
    // loaded models (saving their KV caches) and MCP transports, matching Spring Boot's graceful shutdown.
    let done = Arc::new(AtomicBool::new(false));
    let watcher = {
        let server = server.clone();
        let signal = shutdown.clone();
        let done = done.clone();
        thread::Builder::new()
            .name("console-shutdown".into())
            .spawn(move || {
                while !done.load(Ordering::Acquire) {
                    if signal.load(Ordering::Acquire) {
                        server.close();
                        return;
                    }
                    thread::sleep(Duration::from_millis(20));
                }
            })
            .expect("spawn console shutdown watcher")
    };
    server.serve();
    done.store(true, Ordering::Release);
    let _ = watcher.join();
    server.close();
    drop(server);
    if shutdown.load(Ordering::Acquire) {
        jllm_server::console::log_buffer::err("Shutting down jllm-console");
    }
    std::process::exit(0);
}

const USAGE: &str = launch::USAGE;
