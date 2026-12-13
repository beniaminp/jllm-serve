//! Differential test: the raw requests under `rust/fixtures/server/*.case` were sent to the Java `HttpServer`
//! (Java 21, a stub handler, see docs/11 §11.8) and the response bytes recorded in the `.resp` file next to each.
//! The Rust server, with the equivalent stub handler, must answer with the same bytes. The Java server writes no
//! `Date` header, so nothing needs normalizing.

mod common;

use common::{options, stub, Fixture};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{Shutdown, TcpStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

enum Step {
    Send(Vec<u8>),
    Repeat(usize, Vec<u8>),
    Sleep(u64),
    Half,
}

struct Case {
    name: String,
    config: String,
    steps: Vec<Step>,
    expected: Vec<u8>,
}

/// `"..."` with `\\ \" \r \n \t \xNN`.
fn unquote(s: &str) -> Vec<u8> {
    let s = s.trim();
    let inner = s.strip_prefix('"').and_then(|s| s.strip_suffix('"')).expect("quoted");
    let b = inner.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] != b'\\' {
            out.push(b[i]);
            i += 1;
            continue;
        }
        match b[i + 1] {
            b'\\' => out.push(b'\\'),
            b'"' => out.push(b'"'),
            b'r' => out.push(b'\r'),
            b'n' => out.push(b'\n'),
            b't' => out.push(b'\t'),
            b'x' => {
                out.push(u8::from_str_radix(&inner[i + 2..i + 4], 16).unwrap());
                i += 2;
            }
            c => panic!("bad escape \\{}", c as char),
        }
        i += 2;
    }
    out
}

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/server")
}

fn load() -> Vec<Case> {
    let mut names: Vec<_> = std::fs::read_dir(dir())
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "case"))
        .collect();
    names.sort();
    names
        .into_iter()
        .map(|p| {
            let text = std::fs::read_to_string(&p).unwrap();
            let mut config = String::new();
            let mut steps = Vec::new();
            for line in text.lines() {
                let (cmd, rest) = line.split_once(' ').unwrap_or((line, ""));
                match cmd {
                    "config" => config = rest.to_string(),
                    "send" => steps.push(Step::Send(unquote(rest))),
                    "repeat" => {
                        let (n, q) = rest.split_once(' ').unwrap();
                        steps.push(Step::Repeat(n.parse().unwrap(), unquote(q)));
                    }
                    "sleep" => steps.push(Step::Sleep(rest.parse().unwrap())),
                    "halfclose" => steps.push(Step::Half),
                    other => panic!("{}: unknown step {other}", p.display()),
                }
            }
            Case {
                name: p.file_stem().unwrap().to_string_lossy().into_owned(),
                config,
                steps,
                expected: std::fs::read(p.with_extension("resp")).unwrap(),
            }
        })
        .collect()
}

/// Plays the steps and collects everything the server sends until it closes the connection.
fn play(port: u16, steps: &[Step]) -> Vec<u8> {
    let s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(6))).unwrap();
    let mut rd = s.try_clone().unwrap();
    let reader = thread::spawn(move || {
        let mut v = Vec::new();
        let mut buf = [0u8; 8192];
        while let Ok(n) = rd.read(&mut buf) {
            if n == 0 {
                break;
            }
            v.extend_from_slice(&buf[..n]);
        }
        v
    });
    let mut w = &s;
    let mut ok = true;
    for st in steps {
        match st {
            Step::Send(b) => ok = ok && w.write_all(b).and_then(|()| w.flush()).is_ok(),
            Step::Repeat(n, b) => {
                let mut chunk = Vec::new();
                for _ in 0..*n {
                    chunk.extend_from_slice(b);
                }
                ok = ok && w.write_all(&chunk).is_ok();
            }
            Step::Sleep(ms) => thread::sleep(Duration::from_millis(*ms)),
            Step::Half => {
                let _ = s.shutdown(Shutdown::Write);
            }
        }
    }
    reader.join().unwrap()
}

#[test]
fn rust_server_answers_with_the_bytes_of_the_java_server() {
    let cases = load();
    assert!(cases.len() > 100, "fixtures missing: {} cases", cases.len());
    let fixtures: HashMap<&str, Fixture> = [("plain", None), ("star", Some("*")), ("origin", Some("https://app.example.com"))]
        .into_iter()
        .map(|(n, cors)| (n, Fixture::start(options(cors), stub)))
        .collect();
    let ports: HashMap<String, u16> = fixtures.iter().map(|(k, f)| (k.to_string(), f.server.port())).collect();
    let queue = Arc::new(Mutex::new(cases));
    let failures = Arc::new(Mutex::new(Vec::<String>::new()));
    // a few at a time: the slow-request cases measure time, and the servers cap connections at 16
    let workers: Vec<_> = (0..6)
        .map(|_| {
            let (queue, failures, ports) = (queue.clone(), failures.clone(), ports.clone());
            thread::spawn(move || {
                loop {
                    let Some(c) = queue.lock().unwrap().pop() else { return };
                    let got = play(ports[&c.config], &c.steps);
                    if got != c.expected {
                        failures.lock().unwrap().push(format!(
                            "{}:\n  java: {:?}\n  rust: {:?}",
                            c.name,
                            String::from_utf8_lossy(&c.expected),
                            String::from_utf8_lossy(&got)
                        ));
                    }
                }
            })
        })
        .collect();
    for w in workers {
        w.join().unwrap();
    }
    let f = failures.lock().unwrap();
    assert!(f.is_empty(), "{} case(s) differ from Java:\n{}", f.len(), f.join("\n"));
}
