//! End-to-end checks of the standalone `jllm-console` binary and `docker/entrypoint-rust.sh`: Spring-style options,
//! `JLLM_WEB_*` relaxed environment, engine settings files, API-key auth, autoload through the tiny llama GGUF
//! fixture, graceful SIGTERM shutdown, and entrypoint environment/argument mapping with fake binaries.

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const BIN: &str = env!("CARGO_BIN_EXE_jllm-console");

fn manifest() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn fixture() -> PathBuf {
    manifest().join("../../fixtures/golden/gguf-families/llama.gguf")
}

fn temp_dir(tag: &str) -> tempfile::TempDir {
    tempfile::Builder::new().prefix(&format!("jllm-console-{tag}-")).tempdir().unwrap()
}

fn clean_console_env(cmd: &mut Command) {
    for k in [
        "JLLM_CONFIG",
        "JLLM_API_KEY",
        "JLLM_AUTOLOAD",
        "JLLM_WEB_APIKEY",
        "JLLM_WEB_API_KEY",
        "JLLM_WEB_AUTOLOAD",
        "JLLM_WEB_LOG_LINES",
        "JLLM_WEB_KV_CACHE_MAX_GB",
        "JLLM_EXTRA_CA_CERT",
        "SERVER_PORT",
        "SERVER_ADDRESS",
        "SSL_CERT_FILE",
    ] {
        cmd.env_remove(k);
    }
}

fn http_get(port: u16, path: &str, auth: Option<&str>) -> (u16, String, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let mut req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n");
    if let Some(a) = auth {
        req.push_str(&format!("Authorization: Bearer {a}\r\n"));
    }
    req.push_str("\r\n");
    s.write_all(req.as_bytes()).unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).unwrap();
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let status: u16 = head.split_whitespace().nth(1).and_then(|n| n.parse().ok()).unwrap_or(0);
    let mut headers = HashMap::new();
    for line in head.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    let body = if headers.get("transfer-encoding").map(String::as_str) == Some("chunked") {
        let mut out = String::new();
        let mut rest = body;
        while let Some((size, after)) = rest.split_once("\r\n") {
            let n = usize::from_str_radix(size.trim(), 16).unwrap_or(0);
            if n == 0 {
                break;
            }
            out.push_str(&after[..n.min(after.len())]);
            rest = after.get(n + 2..).unwrap_or("");
        }
        out
    } else {
        body.to_string()
    };
    (status, headers.get("content-type").cloned().unwrap_or_default(), body)
}

fn wait_port(err_log: &Path, timeout: Duration) -> u16 {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Ok(text) = fs::read_to_string(err_log)
            && let Some(line) = text.lines().find(|l| l.starts_with("Listening on http://127.0.0.1:"))
            && let Some(rest) = line.strip_prefix("Listening on http://127.0.0.1:")
            && let Some(port) = rest.split('/').next().and_then(|p| p.parse::<u16>().ok())
        {
            return port;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let text = fs::read_to_string(err_log).unwrap_or_default();
    panic!("console did not print its Listening line within {timeout:?}:\n{text}");
}

fn wait_exit(child: &mut Child, timeout: Duration) -> Option<std::process::ExitStatus> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Ok(Some(st)) = child.try_wait() {
            return Some(st);
        }
        if Instant::now() >= deadline {
            return None;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn console_serves_with_api_key_autoload_engine_files_and_shuts_down_cleanly() {
    let gguf = fixture();
    if !gguf.is_file() {
        eprintln!("SKIPPED: tiny llama fixture {} is absent", gguf.display());
        return;
    }
    let dir = temp_dir("http");
    let models = dir.path().join("models");
    fs::create_dir_all(&models).unwrap();
    fs::write(
        dir.path().join("jllm.properties"),
        format!(
            "model.dir={}\nbackend=cpu\nbackend.ctx=256\nbackend.batch=16\nbackend.threads=2\n\
             backend.cpu.int8-activations=false\nengine.speculative=off\nsampling.temperature=0.2\nchat.thinking=true\n",
            models.display()
        ),
    )
    .unwrap();
    fs::write(dir.path().join("jllm-web.properties"), "sampling.temperature=0.3\n").unwrap();
    let err_log = dir.path().join("console.err");
    let err_file = fs::File::create(&err_log).unwrap();

    let mut cmd = Command::new(BIN);
    cmd.current_dir(dir.path())
        .args(["--server.port=0", "--server.address=127.0.0.1", "--jllm.web.log-lines=500"])
        .env("JLLM_WEB_APIKEY", "secret")
        .env("JLLM_WEB_AUTOLOAD", gguf.display().to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::from(err_file));
    clean_console_env(&mut cmd);
    cmd.env("JLLM_WEB_APIKEY", "secret");
    cmd.env("JLLM_WEB_AUTOLOAD", gguf.display().to_string());
    let mut child = cmd.spawn().expect("spawn jllm-console");
    let port = wait_port(&err_log, Duration::from_secs(20));

    let (st, _, body) = http_get(port, "/api/status", None);
    assert_eq!(st, 401, "no key -> 401: {body}");
    assert!(body.contains("missing or invalid API key"), "{body}");
    let (st, _, body) = http_get(port, "/api/status", Some("secret"));
    assert_eq!(st, 200, "{body}");
    let status = jllm_base::json::parse(&body).unwrap();
    assert_eq!(status.get("apiKeyRequired").and_then(jllm_base::Value::as_bool), Some(true));
    assert_eq!(status.get("loadedModels").and_then(jllm_base::Value::as_i64), Some(1), "{body}");
    assert!(
        status
            .get("settingsFile")
            .and_then(jllm_base::Value::as_str)
            .is_some_and(|f| f.ends_with("jllm-web.properties")),
        "{body}"
    );

    let (st, ctype, page) = http_get(port, "/", None);
    assert_eq!(st, 200, "static console stays public with an API key");
    assert!(ctype.starts_with("text/html"), "{ctype}");
    assert!(page.contains("jllm"), "static index body starts: {}", page.chars().take(80).collect::<String>());

    let (st, _, body) = http_get(port, "/api/settings", Some("secret"));
    assert_eq!(st, 200);
    let views = jllm_base::json::parse(&body).unwrap();
    let find = |key: &str| {
        views
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v.get("key").and_then(jllm_base::Value::as_str) == Some(key))
            .cloned()
            .unwrap()
    };
    // jllm-web.properties overrides jllm.properties; keys only in jllm.properties name that file as their source.
    let temp = find("sampling.temperature");
    assert_eq!(temp.get("value").and_then(jllm_base::Value::as_str), Some("0.3"));
    assert_eq!(temp.get("source").and_then(jllm_base::Value::as_str), Some("web"));
    let think = find("chat.thinking");
    assert_eq!(think.get("value").and_then(jllm_base::Value::as_str), Some("true"));
    assert!(
        think.get("source").and_then(jllm_base::Value::as_str).is_some_and(|s| s.ends_with("jllm.properties")),
        "chat.thinking from jllm.properties: {think:?}"
    );

    let (st, _, body) = http_get(port, "/api/models/loaded", Some("secret"));
    assert_eq!(st, 200);
    let loaded = jllm_base::json::parse(&body).unwrap();
    assert_eq!(loaded.as_array().unwrap().len(), 1, "{body}");
    assert_eq!(loaded.as_array().unwrap()[0].get("id").and_then(jllm_base::Value::as_str), Some("llama"));

    // SIGTERM is handled cleanly by the binary (exit code 0, cache flush / shutdown line).
    let pid = child.id().to_string();
    let killed = Command::new("kill").args(["-TERM", &pid]).status().expect("run kill");
    assert!(killed.success(), "kill -TERM failed");
    let status = wait_exit(&mut child, Duration::from_secs(15)).expect("clean SIGTERM shutdown within 15 s");
    assert_eq!(status.code(), Some(0), "stderr:\n{}", fs::read_to_string(&err_log).unwrap_or_default());
    let err = fs::read_to_string(&err_log).unwrap_or_default();
    assert!(err.contains("Shutting down jllm-console"), "{err}");

    let _ = dir;
}

#[test]
fn console_help_and_bad_options_exit_like_java_cli() {
    let dir = temp_dir("args");
    let run = |args: &[&str]| {
        let mut cmd = Command::new(BIN);
        cmd.current_dir(dir.path()).args(args).stdin(Stdio::null());
        clean_console_env(&mut cmd);
        cmd.output().expect("run jllm-console")
    };
    let out = run(&["--help"]);
    assert_eq!(out.status.code(), Some(0));
    assert!(out.stdout.is_empty());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("usage: jllm-console") && err.contains("--server.port"), "{err}");

    let out = run(&["--server.port=abc"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("server.port must be an integer, got 'abc'"));

    let out = run(&["--server.port=70000"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("server.port must be 0..65535"));

    let out = run(&["--nope=1"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("unknown option --nope"));

    let out = run(&["--jllm.web.kv-cache-min-tokens=0"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("jllm.web.kv-cache-min-tokens must be at least 1, got 0"));

    let out = run(&["stray"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("unexpected argument 'stray'"));
}

#[cfg(unix)]
fn write_exec(path: &Path, body: &str) {
    use std::os::unix::fs::PermissionsExt;
    fs::write(path, body).unwrap();
    let mut p = fs::metadata(path).unwrap().permissions();
    p.set_mode(0o755);
    fs::set_permissions(path, p).unwrap();
}

#[cfg(unix)]
#[test]
fn entrypoint_starts_console_generates_key_and_preserves_cli_mode() {
    let dir = temp_dir("entry");
    let data = dir.path().join("data");
    fs::create_dir_all(&data).unwrap();
    let fake_console = dir.path().join("fake-console");
    write_exec(
        &fake_console,
        "#!/bin/sh\n\
         printf 'CONSOLE_CWD:%s\\n' \"$PWD\"\n\
         printf 'CONSOLE_ARGS:%s\\n' \"$*\"\n\
         printf 'CONSOLE_KEY:%s\\n' \"${JLLM_WEB_APIKEY-unset}\"\n\
         printf 'CONSOLE_AUTOLOAD:%s\\n' \"${JLLM_WEB_AUTOLOAD-unset}\"\n\
         printf 'CONSOLE_CA:%s\\n' \"${SSL_CERT_FILE-unset}\"\n\
         printf 'CONSOLE_HF:%s\\n' \"${HF_TOKEN-unset}\"\n",
    );
    let fake_cli = dir.path().join("fake-cli");
    write_exec(&fake_cli, "#!/bin/sh\nprintf 'CLI_ARGS:%s\\n' \"$*\"\n");
    let entrypoint = manifest().join("../../../docker/entrypoint-rust.sh");
    let tmp = dir.path().join("tmp");
    fs::create_dir_all(&tmp).unwrap();
    let run_entry = |args: &[&str], envs: &[(&str, &str)], data_dir: &Path| {
        let mut cmd = Command::new("sh");
        cmd.arg(&entrypoint).args(args).env("JLLM_CONSOLE_BIN", &fake_console).env("JLLM_BIN", &fake_cli);
        cmd.env("JLLM_DATA_DIR", data_dir).env("TMPDIR", &tmp);
        for k in [
            "JLLM_API_KEY",
            "JLLM_WEB_APIKEY",
            "JLLM_AUTOLOAD",
            "JLLM_WEB_AUTOLOAD",
            "JLLM_EXTRA_CA_CERT",
            "JLLM_HOST",
            "JLLM_PORT",
            "HF_TOKEN",
            "SSL_CERT_FILE",
        ] {
            cmd.env_remove(k);
        }
        for (k, v) in envs {
            cmd.env(k, v);
        }
        cmd.stdin(Stdio::null()).output().expect("run entrypoint")
    };

    // Unset JLLM_API_KEY: generated once into /data/.jllm-api-key, printed, exported as JLLM_WEB_APIKEY.
    let out = run_entry(&["--server.port=9000"], &[("JLLM_AUTOLOAD", "org/repo")], &data);
    assert_eq!(out.status.code(), Some(0), "{}", String::from_utf8_lossy(&out.stderr));
    let so = String::from_utf8_lossy(&out.stdout).into_owned();
    let key_file = data.join(".jllm-api-key");
    let key = fs::read_to_string(&key_file).unwrap();
    assert!(!key.is_empty(), "key generated");
    assert!(so.contains("jllm: the console and the API require this key"), "{so}");
    assert!(
        so.lines().any(|l| l.starts_with("CONSOLE_CWD:") && l.ends_with("/data")),
        "{so}"
    );
    assert!(
        so.contains("CONSOLE_ARGS:--server.address=0.0.0.0 --server.port=8090 --server.port=9000"),
        "{so}"
    );
    assert!(so.contains(&format!("CONSOLE_KEY:{key}")), "{so}");
    assert!(so.contains("CONSOLE_AUTOLOAD:org/repo"), "{so}");
    assert!(so.contains("CONSOLE_CA:unset"), "{so}");

    // Second start reuses the file's key.
    fs::remove_file(data.join("jllm-web.properties")).ok();
    let out = run_entry(&[], &[], &data);
    let so2 = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(so2.contains(&format!("CONSOLE_KEY:{key}")), "{so2}");
    assert!(so2.contains("CONSOLE_ARGS:--server.address=0.0.0.0 --server.port=8090"), "{so2}");

    // "none" disables authentication and prints the Java warning.
    let out = run_entry(&[], &[("JLLM_API_KEY", "none")], &data);
    let so3 = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(so3.contains("JLLM_API_KEY=none"), "{so3}");
    assert!(so3.contains("CONSOLE_KEY:\n"), "empty JLLM_WEB_APIKEY: {so3}");

    // Explicit key wins; no key file is created in a fresh data dir.
    let data2 = dir.path().join("data2");
    fs::create_dir_all(&data2).unwrap();
    let out = run_entry(&[], &[("JLLM_API_KEY", "provided")], &data2);
    let so4 = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(so4.contains("CONSOLE_KEY:provided"), "{so4}");
    assert!(!data2.join(".jllm-api-key").exists(), "no generated file with explicit JLLM_API_KEY");

    // JLLM_EXTRA_CA_CERT becomes an SSL_CERT_FILE bundle with the extra certificate appended.
    let cert = dir.path().join("extra-ca.pem");
    fs::write(&cert, "-----BEGIN CERTIFICATE-----\nMIIB\n-----END CERTIFICATE-----\n").unwrap();
    let out = run_entry(&[], &[("JLLM_EXTRA_CA_CERT", cert.to_str().unwrap()), ("HF_TOKEN", "hf_test")], &data2);
    let so5 = String::from_utf8_lossy(&out.stdout).into_owned();
    let ca_line = so5.lines().find(|l| l.starts_with("CONSOLE_CA:")).expect("CONSOLE_CA line");
    let ca_path = ca_line.strip_prefix("CONSOLE_CA:").unwrap().to_string();
    assert_ne!(ca_path, "unset");
    let bundle = fs::read_to_string(&ca_path).unwrap();
    assert!(bundle.contains("MIIB"), "extra CA appended to bundle");
    assert!(so5.contains("CONSOLE_HF:hf_test"), "{so5}");

    // A file without a certificate fails with Java's message.
    let bad_ca = dir.path().join("bad-ca.pem");
    fs::write(&bad_ca, "not a cert\n").unwrap();
    let out = run_entry(&[], &[("JLLM_EXTRA_CA_CERT", bad_ca.to_str().unwrap())], &data2);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("no certificate in"), "{}", String::from_utf8_lossy(&out.stderr));

    // The jllm CLI is still reachable by its subcommands or an explicit `jllm` word, without key generation.
    let data3 = dir.path().join("data3");
    fs::create_dir_all(&data3).unwrap();
    for (args, want) in [
        (vec!["serve", "--port", "9000"], "CLI_ARGS:serve --port 9000"),
        (vec!["jllm", "--help"], "CLI_ARGS:--help"),
        (vec!["config"], "CLI_ARGS:config"),
        (vec!["bogus"], "CLI_ARGS:bogus"),
    ] {
        let out = run_entry(&args, &[], &data3);
        let so = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(so.contains(want), "args {args:?}: {so}");
    }
    assert!(!data3.join(".jllm-api-key").exists(), "CLI path does not generate a console key");
}
