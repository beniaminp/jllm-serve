//! Differential checks against Java 21: `PassPlanner`, `Admission` (ordering decisions on scripted traces), `TokenLogprob`,
//! `CacheFile` bytes and `MediaPrompt.virtualId`. The fixtures in `fixtures/engine/` were produced by compiling copies of the Java
//! classes in a scratch directory (the harness is not in the repo); `Admission` was run with `System.nanoTime()` replaced by a
//! settable clock and a non-blocking enqueue / poll (the Rust API has the same two halves), and with one change that the Rust
//! port also makes: a background slot whose effective class aged to 0 is not preempted (the Java loop never ends there).
use jllm_engine::engine::admission::{self, Admission, Ops};
use jllm_engine::engine::cache_file::{self, Header};
use jllm_engine::engine::clock::ManualClock;
use jllm_engine::engine::media::virtual_id;
use jllm_engine::engine::planner::{plan, Config, Item, Kind, Pick};
use jllm_engine::engine::TokenLogprob;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

fn fx(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/engine").join(name)
}

fn lines(name: &str) -> Vec<String> {
    std::fs::read_to_string(fx(name)).unwrap_or_else(|e| panic!("{name}: {e}")).lines().map(str::to_string).collect()
}

fn unhex(s: &str) -> Vec<u8> {
    if s == "-" {
        return Vec::new();
    }
    (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect()
}

fn kind(n: &str) -> Kind {
    [Kind::Decode, Kind::Verify, Kind::Chunk][n.parse::<usize>().unwrap()]
}

#[test]
fn pass_planner_matches_java() {
    let mut n = 0;
    for l in lines("planner.txt") {
        let (head, picks) = l.split_once(" =>").unwrap();
        let mut w = head.split(' ');
        assert_eq!(w.next(), Some("plan"));
        let v: Vec<i64> = (0..5).map(|_| w.next().unwrap().parse().unwrap()).collect();
        let cfg = Config::new(v[0] as i32, v[1] as i32, v[2], v[3] as i32).unwrap();
        let items: Vec<Item<String>> = w
            .map(|t| {
                let f: Vec<&str> = t.split(':').collect();
                Item { reference: f[0].to_string(), kind: kind(f[1]), rows: f[2].parse().unwrap(), rank: f[3].parse().unwrap(), enqueued: f[4].parse().unwrap() }
            })
            .collect();
        let got: Vec<String> = plan(&items, v[4], &cfg)
            .iter()
            .map(|p: &Pick<String>| format!("{}:{}:{}", p.reference, p.kind.usize_of_kind(), p.rows))
            .collect();
        assert_eq!(got.join(" "), picks.trim(), "{l}");
        n += 1;
    }
    assert_eq!(n, 400);
}

trait KindIndex {
    fn usize_of_kind(self) -> usize;
}
impl KindIndex for Kind {
    fn usize_of_kind(self) -> usize {
        match self {
            Kind::Decode => 0,
            Kind::Verify => 1,
            Kind::Chunk => 2,
        }
    }
}

#[derive(Clone, Default)]
struct Fake {
    hit: Arc<Mutex<HashMap<String, usize>>>,
    log: Arc<Mutex<Vec<String>>>,
}

impl Ops<String> for Fake {
    fn match_len(&self, slot: &String, prompt: &[i32]) -> usize {
        self.hit.lock().get(&format!("{slot}/{}", prompt[0])).copied().unwrap_or(0)
    }
    fn pause(&self, slot: &String) -> bool {
        self.log.lock().push(format!("pause:{slot}"));
        true
    }
    fn resume(&self, slot: &String) {
        self.log.lock().push(format!("resume:{slot}"));
    }
}

#[test]
fn admission_decisions_match_java_on_scripted_arrival_traces() {
    let all = lines("admission.txt");
    let mut it = all.iter().peekable();
    let (mut traces, mut steps, mut pauses) = (0, 0, 0);
    while let Some(head) = it.next() {
        let w: Vec<&str> = head.split(' ').collect();
        assert_eq!(w[0], "trace", "{head}");
        let nslots: usize = w[1].parse().unwrap();
        let slots: Vec<String> = (0..nslots).map(|i| format!("s{i}")).collect();
        let cfg = admission::Config { max_running: w[2].parse().unwrap(), preempt: w[3] == "true", session_max: w[4].parse().unwrap(), age_promote: w[5].parse::<i64>().unwrap() * 1_000_000 };
        let fake = Fake::default();
        let clock = Arc::new(ManualClock::new(1_000_000_000));
        let q = Admission::with_clock(slots, Box::new(fake.clone()), cfg, clock.clone());
        let mut tickets = Vec::new();
        let mut granted: Vec<Option<String>> = Vec::new();
        while let Some(op) = it.next() {
            if op == "end" {
                break;
            }
            let f: Vec<&str> = op.split(' ').collect();
            assert_eq!(f[0], "op", "{op}");
            match f[1] {
                "enqueue" => {
                    let session = if f[5] == "-" { None } else { Some(f[5]) };
                    tickets.push(q.enqueue(&[f[3].parse().unwrap()], f[4].parse().unwrap(), session));
                    granted.push(None);
                }
                "release" => q.release(&f[2].to_string()),
                "hit" => {
                    fake.hit.lock().insert(format!("{}/{}", f[2], f[3]), f[4].parse().unwrap());
                }
                "advance" => clock.advance_ms(f[2].parse().unwrap()),
                "redispatch" => q.redispatch(),
                other => panic!("op {other}"),
            }
            let exp = it.next().unwrap();
            // the state: poll every ticket (Java's poll is idempotent, Rust's hands a grant over once)
            let mut g = String::from("exp G=");
            for (i, t) in tickets.iter().enumerate() {
                if granted[i].is_none() {
                    granted[i] = q.poll(*t);
                }
                g.push_str(&format!("{}:{},", i + 1, granted[i].as_deref().unwrap_or("-")));
            }
            let log = std::mem::take(&mut *fake.log.lock());
            pauses += log.len();
            let st = q.stats();
            g.push_str(&format!(" L={} S={},{},{},{} Q={} P={} R={}", if log.is_empty() { "-".to_string() } else { log.join(";") }, st[0], st[1], st[2], st[3], q.queued(), q.paused_slots(), q.running_slots()));
            assert_eq!(&g, exp, "trace {traces}, after `{op}`");
            steps += 1;
        }
        traces += 1;
    }
    assert_eq!(traces, 80);
    assert!(steps > 3000 && pauses > 20, "{steps} steps, {pauses} pause/resume calls: the traces exercise preemption");
}

fn f32_of(h: &str) -> f32 {
    f32::from_bits(u32::from_str_radix(h, 16).unwrap())
}

#[test]
fn token_logprob_matches_java() {
    let mut worst = 0u32;
    let mut n = 0;
    for l in lines("logprobs.txt") {
        let (head, tail) = l.split_once(" => ").unwrap();
        let w: Vec<&str> = head.split(' ').collect();
        let (vocab, token, top, len): (usize, i32, usize, usize) = (w[1].parse().unwrap(), w[2].parse().unwrap(), w[3].parse().unwrap(), w[4].parse().unwrap());
        let z: Vec<f32> = w[5..5 + len].iter().map(|h| f32_of(h)).collect();
        let got = TokenLogprob::of(&z, vocab, token, top);
        let t: Vec<&str> = tail.split(' ').collect();
        let want_lp = f32_of(t[0]);
        let k: usize = t[1].parse().unwrap();
        assert_eq!(got.top_tokens.len(), k);
        let mut cmp = |a: f32, b: f32| {
            let d = a.to_bits().abs_diff(b.to_bits());
            worst = worst.max(d);
            assert!(d <= 1, "{l}: {a} vs {b}");
        };
        cmp(got.logprob, want_lp);
        for i in 0..k {
            let (id, v) = t[2 + i].split_once(':').unwrap();
            assert_eq!(got.top_tokens[i], id.parse::<i32>().unwrap(), "{l}");
            cmp(got.top_logprobs[i], f32_of(v));
        }
        n += 1;
    }
    assert_eq!(n, 60);
    eprintln!("TokenLogprob: worst difference from Java {worst} ulp of f32");
}

#[test]
fn cache_files_are_byte_identical_to_java() {
    let mut n = 0;
    for l in lines("cache_files.txt") {
        let w: Vec<&str> = l.split(' ').collect();
        match w[0] {
            "file" => {
                let (name, fp, fmt, cnt) = (w[1], String::from_utf8(unhex(w[2])).unwrap(), String::from_utf8(unhex(w[3])).unwrap(), w[4].parse::<usize>().unwrap());
                let tokens: Vec<i32> = w[5..5 + cnt].iter().map(|t| t.parse().unwrap()).collect();
                assert_eq!(w[5 + cnt], "body");
                let body = unhex(w[6 + cnt]);
                // Java's file reads back
                let h = cache_file::read_header(&fx(name)).unwrap();
                assert_eq!((h.fingerprint.as_str(), h.format.as_str()), (fp.as_str(), fmt.as_str()), "{name}");
                assert_eq!(h.tokens, tokens);
                // and ours is the same bytes
                let out = std::env::temp_dir().join(format!("jllm-java-{}-{name}", std::process::id()));
                let b2 = body.clone();
                cache_file::write(&out, &Header { fingerprint: fp, format: fmt, tokens }, move |w| Ok(w.write_all(&b2)?)).unwrap();
                assert_eq!(std::fs::read(&out).unwrap(), std::fs::read(fx(name)).unwrap(), "{name}");
                // reading hands over the body right after the header
                let mut got = Vec::new();
                cache_file::read(&out, &h.fingerprint, &h.format, |_, r| Ok(std::io::Read::read_to_end(r, &mut got).map(|_| ())?)).unwrap();
                assert_eq!(got, body);
                std::fs::remove_file(out).unwrap();
                n += 1;
            }
            "vid" => {
                let s = String::from_utf8(unhex(w[1])).unwrap();
                assert_eq!(virtual_id(&s), w[2].parse::<i32>().unwrap(), "{s:?}");
                n += 1;
            }
            x => panic!("{x}"),
        }
    }
    assert_eq!(n, 9);
}

#[test]
fn cache_file_rejects_what_java_rejects() {
    let d = std::env::temp_dir().join(format!("jllm-java-bad-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let err = |bytes: &[u8]| {
        let f = d.join("bad.kv");
        std::fs::write(&f, bytes).unwrap();
        cache_file::read_header(&f).unwrap_err().to_string()
    };
    assert_eq!(err(b"NOTJLLMX"), "not a saved jllm KV cache");
    assert_eq!(err(b""), "not a saved jllm KV cache");
    let mut b = b"JLLMKV01".to_vec();
    b.extend([0, 1, b'a', 0, 1, b'b', 0xFF, 0xFF, 0xFF, 0xFF]);
    assert_eq!(err(&b), "corrupt saved cache header (-1 tokens)");
    let mut b = b"JLLMKV01".to_vec();
    b.extend([0, 1, b'a', 0, 1, b'b', 0, 0, 0, 3, 0, 0, 0, 1]);
    assert_eq!(err(&b), "the saved cache file is truncated");
    std::fs::remove_dir_all(d).unwrap();
}
