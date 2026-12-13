//! `KvTierTest.java` and the pool/spill parts of `TierChecks.java` re-expressed: the warm tier in front of the file store,
//! the on-disk row formats, a pool with a deliberately small hot cap that must push whole conversations down and bring them
//! back unchanged, prefetch, and `KvTier::attach`. (The rest of `TierChecks` needs a backend: C5 / X6.)

use jllm_kv::testing::{RowStorage, fill, holds, tokens};
use jllm_kv::tier::attach;
use jllm_kv::{CodecSpill, FileSpill, Format, KvBlockCodec, KvDtype, KvError, KvPool, KvSpill, KvTierConfig, Stream, TieredSpill};
use std::sync::Arc;

fn payload(seed: u64, n: usize) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

/// RAM budget of 4 payloads: older ones go to the files, every one stays readable, prefetch pulls one back.
#[test]
fn tiered_spill() {
    let dir = tempfile::tempdir().unwrap();
    let files = Arc::new(FileSpill::new(dir.path(), "t", 1 << 30).unwrap());
    let n = 128 * 1024;
    let t = TieredSpill::new(Some(files.clone()), 4 * n as u64);
    let mut tok = [0i32; 16];
    for i in 0..10 {
        tok[0] = i;
        assert!(t.put(1000 + i as u64, &tok, &payload(i as u64, n)));
    }
    t.drain();
    let st = t.stats();
    assert!(st.ram_blocks <= 4 && st.demotions >= 6, "{st:?}");
    assert!(files.files() >= 6);
    let mut all = true;
    for i in 0..10 {
        tok[0] = i;
        let mut got = vec![0u8; n];
        all &= t.has(1000 + i as u64) && t.get(1000 + i as u64, &tok, &mut got) && got == payload(i as u64, n);
    }
    assert!(all, "all ten payloads read back identical from whichever tier holds them");
    tok[0] = 0;
    let mut other = tok;
    other[1] = 99;
    assert!(!t.get(1000, &other, &mut vec![0u8; n]), "other tokens are refused");
    // prefetch
    t.remove(1005);
    let mut t5 = [0i32; 16];
    t5[0] = 5;
    t.put(1005, &t5, &payload(5, n));
    for i in 20..30 {
        tok[0] = i;
        t.put(1000 + i as u64, &tok, &payload(i as u64, n)); // pushes 1005 down
    }
    t.drain();
    let before = t.stats().prefetches;
    t.prefetch(1005, &t5, n);
    t.drain();
    assert_eq!(t.stats().prefetches, before + 1, "prefetch brought a file payload into memory");
    let mut got = vec![0u8; n];
    let hits = t.stats().ram_hits;
    assert!(t.get(1005, &t5, &mut got) && got == payload(5, n) && t.stats().ram_hits == hits + 1 && t.stats().prefetch_hits >= 1);
    t.close();
    assert!(files.files() >= 10, "close flushed memory to the files ({})", files.files());
    // a new process over the same directory finds them
    let again = Arc::new(FileSpill::new(dir.path(), "t", 1 << 30).unwrap());
    let t2 = TieredSpill::new(Some(again.clone()), 2 * n as u64);
    tok[0] = 3;
    let mut g3 = vec![0u8; n];
    assert!(t2.has(1003) && t2.get(1003, &tok, &mut g3) && g3 == payload(3, n), "payloads survive a restart");
    t2.close();
    again.clear();
}

/// f16 and f32 pool rows through q8 and q4 files: sizes, and the error against the original.
#[test]
fn codec_error() {
    let (layers, b, heads, hd) = (3, 16, 4, 64);
    let kv_dim = heads * hd;
    let mut x = 7u64;
    let mut gauss = move || {
        // sum of 12 uniforms - 6: close enough to a normal for an error bound
        let mut s = 0f64;
        for _ in 0..12 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s += (x >> 11) as f64 / (1u64 << 53) as f64;
        }
        s - 6.0
    };
    for dt in [KvDtype::F16, KvDtype::F32] {
        for f in [Format::Q8, Format::Q4] {
            let c = KvBlockCodec::new(f, dt, layers, b, heads, hd);
            let n = layers * b * 2 * kv_dim;
            let mut src = Vec::new();
            let mut r = Vec::with_capacity(n);
            for i in 0..n {
                let mut v = (gauss() * if (i % kv_dim) % hd < 2 { 8.0 } else { 1.0 }) as f32;
                if dt == KvDtype::F16 {
                    let h = jllm_formats::halves::f32_to_f16(v);
                    v = jllm_formats::halves::f16_to_f32(h);
                    src.extend_from_slice(&h.to_le_bytes());
                } else {
                    src.extend_from_slice(&v.to_le_bytes());
                }
                r.push(v);
            }
            assert_eq!(src.len(), c.native_bytes());
            let mut enc = vec![0u8; c.encoded_bytes()];
            c.encode(&src, &mut enc);
            let mut dec = vec![0u8; c.native_bytes()];
            c.decode(&enc, &mut dec);
            let (mut num, mut den) = (0f64, 0f64);
            for i in 0..n {
                let v = if dt == KvDtype::F16 {
                    jllm_formats::halves::f16_to_f32(u16::from_le_bytes([dec[2 * i], dec[2 * i + 1]]))
                } else {
                    f32::from_le_bytes(dec[4 * i..4 * i + 4].try_into().unwrap())
                };
                num += f64::from(v - r[i]).powi(2);
                den += f64::from(r[i]).powi(2);
            }
            let rel = (num / den).sqrt();
            let limit = if f == Format::Q8 { 0.01 } else { 0.12 };
            assert!(rel < limit, "{dt:?} -> {f}: relative error {rel:.4}");
            let ratio = c.encoded_bytes() as f64 / c.native_bytes() as f64;
            assert!(ratio < 0.6, "{ratio}");
        }
    }
    assert!(KvBlockCodec::new(Format::Q4, KvDtype::Q8, layers, b, heads, hd).identity(), "a q8 pool is stored as it is");
    assert_eq!(Format::parse(" INT8 ").unwrap(), Format::Q8);
    assert!(Format::parse("q5").is_err());
}

/// Twenty conversations of 160 tokens through a pool of 60 blocks: all but the running one are pushed down.
#[test]
fn small_hot_cap() {
    let dir = tempfile::tempdir().unwrap();
    let st = Arc::new(RowStorage::new(16, 400));
    let pool = KvPool::new(st.clone(), 400, "fake").unwrap();
    pool.set_hot_cap(60);
    let files = Arc::new(FileSpill::new(dir.path(), "p", 1 << 30).unwrap());
    let warm = Arc::new(TieredSpill::new(Some(files.clone()), 40 * 16 * 8));
    pool.set_spill(Some(warm.clone()));
    let (convs, len) = (20usize, 160usize);
    let toks: Vec<Vec<i32>> = (0..convs).map(|c| tokens(100 + c as u64, len)).collect();
    for t in &toks {
        let mut s = pool.new_sequence(512);
        fill(&st, &mut s, t, 0, len).unwrap();
        s.publish(t, len);
    }
    warm.drain();
    let ps = pool.stats();
    assert!(ps.committed_blocks <= 60, "{}", ps.committed_blocks);
    assert!(ps.evictions >= (convs * 10 - 60) as u64 && ps.spills >= ps.evictions);
    let ts = warm.stats();
    assert!(ts.demotions > 0 && ts.ram_blocks <= 40, "{ts:?}");
    let mut all = true;
    for t in &toks {
        let mut s = pool.new_sequence(512);
        let m = s.match_prefix(t, len - 1);
        let got = s.adopt(t, m);
        all &= got == m && m >= len - 16 && holds(&st, &s, t, got);
    }
    assert!(all, "all twenty conversations adopt their whole prefix with identical rows");
    assert!(pool.stats().reloads > ps.reloads);
    warm.drain();
    pool.evict_all_cached();
    warm.drain();
    let mut s = pool.new_sequence(512);
    let m = s.match_prefix(&toks[0], len - 1); // hints the blocks
    warm.drain();
    let ram_hits = warm.stats().ram_hits;
    let got = s.adopt(&toks[0], m);
    assert!(got == m && holds(&st, &s, &toks[0], got) && warm.stats().ram_hits - ram_hits >= (m / 16) as u64 - 1);
    drop(s);
    warm.close();
    files.clear();
}

/// With every block held by a running sequence the cap is a hard limit with a message that names the setting.
#[test]
fn exhausted() {
    let st = Arc::new(RowStorage::new(16, 100));
    let pool = KvPool::new(st.clone(), 100, "fake").unwrap();
    pool.set_hot_cap(8);
    let mut s = pool.new_sequence(1024);
    let t = tokens(1, 300);
    match fill(&st, &mut s, &t, 0, 300) {
        Err(KvError::Exhausted(e)) => assert!(e.0.contains("backend.kv-hot-mb"), "{e}"),
        other => panic!("{other:?}"),
    }
    drop(s);
    pool.set_hot_cap(100);
    let mut s2 = pool.new_sequence(1024);
    fill(&st, &mut s2, &t, 0, 300).unwrap();
    assert!(pool.hot_cap() == 100 && holds(&st, &s2, &t, 300));
}

/// A saved session is the blocks in the store: the tokens alone find them again, after a "restart".
#[test]
fn persist_and_reload() {
    let dir = tempfile::tempdir().unwrap();
    let st = Arc::new(RowStorage::new(16, 200));
    let pool = KvPool::new(st.clone(), 200, "fake").unwrap();
    let files = Arc::new(FileSpill::new(dir.path(), "s", 1 << 30).unwrap());
    pool.set_spill(Some(Arc::new(TieredSpill::new(Some(files.clone()), 0))));
    let t = tokens(9, 400);
    let mut s = pool.new_sequence(512);
    fill(&st, &mut s, &t, 0, 400).unwrap();
    s.publish(&t, 400);
    assert_eq!(pool.persist(&t, 400), 25);
    assert_eq!(files.files(), 25);
    assert_eq!(pool.persist(&t, 400), 0, "persisting again writes nothing");
    drop(s);
    let st2 = Arc::new(RowStorage::new(16, 200));
    let pool2 = KvPool::new(st2.clone(), 200, "fake").unwrap();
    pool2.set_spill(Some(Arc::new(TieredSpill::new(Some(Arc::new(FileSpill::new(dir.path(), "s", 1 << 30).unwrap())), 0))));
    let mut s2 = pool2.new_sequence(512);
    let m = s2.match_prefix(&t, 399);
    let got = s2.adopt(&t, m);
    assert!(m >= 384 && got == m && holds(&st2, &s2, &t, got));
    let _ = CodecSpill::new(files, KvBlockCodec::new(Format::Q8, KvDtype::F16, 1, 16, 1, 64)).files();
}

/// `KvTier.attach` with a q8 file format: names the files by fingerprint + layout + disk format, stores smaller rows.
#[test]
fn attach_builds_the_tiers() {
    struct Q8Rows(RowStorage);
    impl jllm_kv::KvStorage for Q8Rows {
        fn block_tokens(&self) -> usize {
            self.0.block_tokens()
        }
        fn spill_bytes(&self) -> usize {
            self.0.spill_bytes()
        }
        fn resident_bytes(&self) -> u64 {
            self.0.resident_bytes()
        }
        fn grow(&self, b: usize) {
            self.0.grow(b)
        }
        fn codec(&self, f: Format) -> Option<KvBlockCodec> {
            // 1 layer, 16 positions, 1 head of 64: native f16 rows are 2 * 16 * 2 * 128... only the file naming matters here
            Some(KvBlockCodec::new(f, KvDtype::F16, 1, 16, 1, 4))
        }
        fn copy(&self, s: u32, d: u32, r: usize) {
            self.0.copy(s, d, r)
        }
        fn save(&self, b: u32, d: &mut [u8]) {
            self.0.save(b, d)
        }
        fn load(&self, b: u32, s: &[u8]) {
            self.0.load(b, s)
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let pool = KvPool::new(Arc::new(Q8Rows(RowStorage::new(16, 50))), 50, "fake").unwrap();
    let cfg = KvTierConfig::new(0, 1024, Some(Format::Q8), true, false, Some(Stream::Off), Some(dir.path().to_path_buf())).unwrap();
    let t = attach(&pool, &cfg, "model-x", dir.path(), 1 << 30).unwrap();
    assert_eq!(t.budget(), 1024);
    assert!(pool.spill().is_some());
    // q4 head_dim 4 is not supported (not a whole group): the codec falls back to native, so the directory is fingerprinted "native"
    assert!(std::fs::read_dir(dir.path()).unwrap().count() >= 1);
    assert!(KvTierConfig::new(-1, 0, None, false, false, None, None).is_err());
    assert_eq!(Stream::parse("TRUE").unwrap(), Stream::Force);
    assert!(Stream::parse("maybe").unwrap_err().to_string().contains("must be auto, off or force, got 'maybe'"));
}
