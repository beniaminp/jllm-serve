//! Differential tests against Java 21 (copies of `kv/*.java` compiled in the scratchpad, harness kept out of the repo):
//!
//! * `pool_trace`: the scripted scenario `fixtures/kv/pool_scenario.txt` run through the pool; after every operation the
//!   block table of each sequence, the refcounts and the counters must equal what Java printed (`pool_trace.txt`): the same
//!   block ids, evictions, spills, reloads, copy on write, dedups, path hashes.
//! * `codec_*`: `KvBlockCodec` output (and decode output) byte for byte, for f32 and f16 pools in q8 and q4.
//! * `java_block_file`: a `.kvb` file written by Java's `FileSpill` is read by `FileSpill`, and our own `put` writes the
//!   same bytes.

use jllm_kv::testing::{RowStorage, row_values, tokens};
use jllm_kv::{FileSpill, Format, KvBlockCodec, KvDtype, KvPool, KvSpill, PagedSequence, Suspended};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/kv")
}

type Seq = Arc<Mutex<PagedSequence>>;

fn run_scenario(dir: &std::path::Path) -> String {
    let text = std::fs::read_to_string(fixtures().join("pool_scenario.txt")).unwrap();
    let (mut b, mut max, mut hot) = (4usize, 20usize, 0usize);
    let (mut spill_file, mut spill_max) = (false, 0u64);
    let mut pool: Option<Arc<KvPool>> = None;
    let mut st: Option<Arc<RowStorage>> = None;
    let mut seqs: BTreeMap<usize, Seq> = BTreeMap::new();
    let mut susp: HashMap<usize, Suspended> = HashMap::new();
    let mut toks: HashMap<String, Vec<i32>> = HashMap::new();
    let mut out = String::new();
    for line in text.lines() {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let w: Vec<&str> = line.split_whitespace().collect();
        let op = w[0];
        if op == "config" {
            match w[1] {
                "B" => b = w[2].parse().unwrap(),
                "max" => max = w[2].parse().unwrap(),
                "hot" => hot = w[2].parse().unwrap(),
                "spill" => {
                    spill_file = w[2] == "file";
                    if w.len() > 3 {
                        spill_max = w[3].parse().unwrap();
                    }
                }
                _ => panic!("{line}"),
            }
            continue;
        }
        if pool.is_none() {
            let s = Arc::new(RowStorage::new(b, 256));
            let p = KvPool::new(s.clone(), max, "trace").unwrap();
            if hot > 0 {
                p.set_hot_cap(hot);
            }
            if spill_file {
                p.set_spill(Some(Arc::new(FileSpill::new(dir, "trace", spill_max).unwrap())));
            }
            st = Some(s);
            pool = Some(p);
        }
        let pool = pool.as_ref().unwrap();
        let st = st.as_ref().unwrap();
        writeln!(out, "> {}", line.trim()).unwrap();
        let n = |i: usize| -> usize { w[i].parse().unwrap() };
        let sq = |i: usize, seqs: &BTreeMap<usize, Seq>| -> Seq { seqs[&n(i)].clone() };
        let holds = |s: &PagedSequence, t: &[i32], len: usize| {
            let v = row_values(t);
            (0..len).all(|p| st.row(s.block(p / b), p % b) == v[p])
        };
        match op {
            "tok" => {
                let t: Vec<i32> = match w[2] {
                    "gen" => tokens(w[3].parse().unwrap(), n(4)),
                    "fork" => {
                        let o = &toks[w[3]];
                        let mut r = o[..n(4)].to_vec();
                        r.extend(tokens(w[5].parse().unwrap(), n(6)));
                        r
                    }
                    "lit" => w[3..].iter().map(|x| x.parse().unwrap()).collect(),
                    _ => panic!("{line}"),
                };
                writeln!(out, "  len={}", t.len()).unwrap();
                toks.insert(w[1].to_string(), t);
                continue;
            }
            "hash" => {
                let t = &toks[w[1]];
                let mut h = jllm_kv::root_hash();
                let mut sb = String::from("  hashes:");
                let mut i = 0;
                while i + b <= n(2) {
                    h = jllm_kv::path_hash(h, &t[i..i + b]);
                    write!(sb, " {h:x}").unwrap();
                    i += b;
                }
                writeln!(out, "{sb}").unwrap();
                continue;
            }
            "seq" => {
                seqs.insert(n(1), Arc::new(Mutex::new(pool.new_sequence(n(2)))));
            }
            "write" => {
                let s = sq(1, &seqs);
                let mut s = s.lock().unwrap();
                let t = &toks[w[2]];
                let (from, to) = (n(3), n(4));
                match s.begin_write(from, to - from) {
                    Ok(()) => {
                        let v = row_values(t);
                        for (p, &val) in v.iter().enumerate().take(to).skip(from) {
                            st.set_row(s.block(p / b), p % b, val);
                        }
                        writeln!(out, "  ok holds={}", holds(&s, t, to)).unwrap();
                    }
                    Err(jllm_kv::KvError::Exhausted(_)) => writeln!(out, "  EXHAUSTED").unwrap(),
                    Err(e) => panic!("{e}"),
                }
            }
            "publish" => sq(1, &seqs).lock().unwrap().publish(&toks[w[2]], n(3)),
            "match" => {
                let m = sq(1, &seqs).lock().unwrap().match_detail(&toks[w[2]], n(3));
                writeln!(out, "  match={} spilled={}", m.tokens, m.spilled).unwrap();
            }
            "adopt" => {
                let s = sq(1, &seqs);
                let mut s = s.lock().unwrap();
                let g = s.adopt(&toks[w[2]], n(3));
                writeln!(out, "  adopted={g} holds={}", holds(&s, &toks[w[2]], g)).unwrap();
            }
            "trunc" => sq(1, &seqs).lock().unwrap().truncate(n(2)),
            "clear" => sq(1, &seqs).lock().unwrap().clear(),
            "close" => {
                seqs.remove(&n(1));
            }
            "share" => {
                let (a, o) = (sq(1, &seqs), sq(2, &seqs));
                a.lock().unwrap().share_from(&o.lock().unwrap(), n(3)).unwrap();
            }
            "snap" => {
                let s = sq(2, &seqs).lock().unwrap().snapshot(n(3)).unwrap();
                seqs.insert(n(1), Arc::new(Mutex::new(s)));
            }
            "suspend" => {
                let s = sq(1, &seqs).lock().unwrap().suspend(&toks[w[2]], n(3)).unwrap();
                susp.insert(n(1), s);
            }
            "resume" => {
                let g = sq(1, &seqs).lock().unwrap().resume(susp.remove(&n(1)).unwrap(), &toks[w[2]]);
                writeln!(out, "  resumed={g}").unwrap();
            }
            "persist" => writeln!(out, "  written={}", pool.persist(&toks[w[1]], n(2))).unwrap(),
            "evictall" => writeln!(out, "  evicted={}", pool.evict_all_cached()).unwrap(),
            "reclaim" => {
                let s = sq(1, &seqs);
                pool.set_reclaimer(Some(Arc::new(move |g| {
                    let Ok(mut s) = s.try_lock() else { return false };
                    let any = s.blocks() > 0;
                    g.clear(&mut s);
                    any
                })));
            }
            "noreclaim" => pool.set_reclaimer(None),
            "sharing" => pool.set_sharing(w[1] == "on"),
            _ => panic!("{line}"),
        }
        let mut sb = String::from("  seqs:");
        for (i, s) in &seqs {
            let s = s.lock().unwrap();
            let t: Vec<String> = s.table().iter().map(|x| x.to_string()).collect();
            write!(sb, " s{i}:{}:[{}]", s.length(), t.join(",")).unwrap();
        }
        writeln!(out, "{sb}").unwrap();
        let mut sb = String::from("  refs:");
        for blk in 0..pool.committed_blocks() as u32 {
            if pool.refs(blk) > 0 {
                write!(sb, " {blk}:{}", pool.refs(blk)).unwrap();
            }
        }
        writeln!(out, "{sb}").unwrap();
        let s = pool.stats();
        writeln!(
            out,
            "  stats: used={} cached={} free={} resident={} committed={} ev={} sp={} rel={} cow={} dd={} files={} sbytes={} hints={}",
            s.used_blocks, s.cached_blocks, s.free_blocks, s.resident_blocks, s.committed_blocks, s.evictions, s.spills,
            s.reloads, s.copies_on_write, s.dedups, s.spill_files, s.spill_bytes, s.prefetch_hints
        )
        .unwrap();
    }
    out
}

#[test]
fn pool_trace() {
    let dir = tempfile::tempdir().unwrap();
    let got = run_scenario(dir.path());
    let want = std::fs::read_to_string(fixtures().join("pool_trace.txt")).unwrap();
    for (i, (g, w)) in got.lines().zip(want.lines()).enumerate() {
        assert_eq!(g, w, "trace line {}", i + 1);
    }
    assert_eq!(got.lines().count(), want.lines().count());
}

fn input(dt: KvDtype, bytes: usize) -> Vec<u8> {
    let (l, bt, h, hd) = (2usize, 16usize, 2usize, 64usize);
    let kv = h * hd;
    let n = l * bt * 2 * kv;
    let mut out = Vec::with_capacity(bytes);
    for i in 0..n {
        let x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0x1234567);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let mut v = ((z % 2001) as i32 - 1000) as f32 / 125.0;
        if (i % kv) % hd < 2 {
            v *= 8.0;
        }
        if dt == KvDtype::F16 {
            out.extend_from_slice(&jllm_formats::halves::f32_to_f16(v).to_le_bytes());
        } else {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

fn codec_case(dt: KvDtype, f: Format) {
    let c = KvBlockCodec::new(f, dt, 2, 16, 2, 64);
    let inp = input(dt, c.native_bytes());
    assert_eq!(inp.len(), c.native_bytes());
    let mut enc = vec![0u8; c.encoded_bytes()];
    c.encode(&inp, &mut enc);
    let base = format!("codec_{}_{}", dt.name().to_lowercase(), f);
    let want = std::fs::read(fixtures().join(format!("{base}.enc"))).unwrap();
    assert!(enc == want, "{base}: encoded bytes differ from Java's");
    let mut dec = vec![0u8; c.native_bytes()];
    c.decode(&enc, &mut dec);
    let want = std::fs::read(fixtures().join(format!("{base}.dec"))).unwrap();
    assert!(dec == want, "{base}: decoded bytes differ from Java's");
}

#[test]
fn codec_f32_q8() {
    codec_case(KvDtype::F32, Format::Q8);
}
#[test]
fn codec_f32_q4() {
    codec_case(KvDtype::F32, Format::Q4);
}
#[test]
fn codec_f16_q8() {
    codec_case(KvDtype::F16, Format::Q8);
}
#[test]
fn codec_f16_q4() {
    codec_case(KvDtype::F16, Format::Q4);
}

#[test]
fn java_block_file() {
    let tk = tokens(7, 16);
    let h = jllm_kv::path_hash(jllm_kv::root_hash(), &tk);
    assert_eq!(format!("{h:x}"), "8f76dc7b8e2ab08", "path hash equals Java's");
    // copy the Java-written directory tree and open it
    let tmp = tempfile::tempdir().unwrap();
    let src = fixtures().join("spill");
    let sub = std::fs::read_dir(&src).unwrap().next().unwrap().unwrap().file_name();
    assert_eq!(sub.to_str().unwrap(), "433eed48acee49fa", "fingerprint directory name equals Java's");
    std::fs::create_dir_all(tmp.path().join(&sub)).unwrap();
    let file = format!("{h:x}.kvb");
    std::fs::copy(src.join(&sub).join(&file), tmp.path().join(&sub).join(&file)).unwrap();
    let fs = FileSpill::new(tmp.path(), "fixture-fp", 1 << 30).unwrap();
    assert!(fs.has(h) && fs.files() == 1);
    let want = std::fs::read(fixtures().join("codec_f16_q4.enc")).unwrap();
    let mut buf = vec![0u8; want.len()];
    assert!(fs.get(h, &tk, &mut buf));
    assert!(buf == want, "payload of the Java-written file");
    let mut other = tk.clone();
    other[3] += 1;
    assert!(!fs.get(h, &other, &mut buf), "other tokens are refused");
    // and what we write is byte-identical
    let tmp2 = tempfile::tempdir().unwrap();
    let fs2 = FileSpill::new(tmp2.path(), "fixture-fp", 1 << 30).unwrap();
    assert!(fs2.put(h, &tk, &want));
    let mine = std::fs::read(fs2.directory().join(&file)).unwrap();
    assert!(mine == std::fs::read(src.join(&sub).join(&file)).unwrap(), "Rust writes the same file bytes");
}
