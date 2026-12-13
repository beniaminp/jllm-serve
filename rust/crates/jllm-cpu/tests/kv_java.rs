//! The CPU KV caches against Java's `KvCache` (fixtures/cpu/kv, made from the Java classes compiled on Java 21 and run with
//! `-XX:UseAVX=2`, i.e. the 8 float lanes of the Rust kernels): for random q / k / v at several positions, every element
//! type (f32, f16, q8 plain and with rotated keys, q4 without and with a recent window of 5), the head layouts 16/8 x 128
//! and 16/8 x 64, windows, soft caps, chunked attention and sinks, a 300 position cache through the multi-block kernels:
//! the attention outputs bit for bit, the layout string, and the saved state byte for byte (the whole bytes when small,
//! else their FNV-1a hash); a cache restored from the bytes Java saved continues with Java's output.

mod common;
use common::*;
use jllm_cpu::ThreadPool;
use jllm_cpu::kv::{AttnOpts, HeadShape, KvCache};
use jllm_kv::KvDtype;

struct Gen(Rng);

impl Gen {
    fn gauss(&mut self, n: usize, mul: f32) -> Vec<f32> {
        (0..n).map(|_| self.0.gauss() * mul).collect()
    }
}

fn fnv(b: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

struct Setting {
    name: &'static str,
    window: i32,
    softcap: f32,
    chunk: i32,
    sinks: bool,
}

fn save(kv: &KvCache, n: usize) -> Vec<u8> {
    let mut v = Vec::new();
    kv.write(n, &mut v).unwrap();
    v
}

fn run_kind(file: &str, dt: KvDtype, recent: usize, rot: bool) {
    let c = read_container(&format!("kv/kv-{file}.bin"));
    let layouts = [("g16x8h128", 16usize, 8usize, 128usize), ("g16x8h64", 16, 8, 64)];
    let settings = [
        Setting { name: "plain", window: 0, softcap: 0.0, chunk: 0, sinks: false },
        Setting { name: "win6cap5", window: 6, softcap: 5.0, chunk: 0, sinks: false },
        Setting { name: "chunk5sink", window: 0, softcap: 0.0, chunk: 5, sinks: true },
    ];
    let long = [Setting { name: "plain", window: 0, softcap: 0.0, chunk: 0, sinks: false }, Setting { name: "win150", window: 150, softcap: 0.0, chunk: 0, sinks: false }];
    let mut cases: Vec<(&str, usize, usize, usize, &Setting, bool)> = Vec::new();
    for l in &layouts {
        for s in &settings {
            cases.push((l.0, l.1, l.2, l.3, s, false));
        }
    }
    for s in &long {
        cases.push(("g16x8h64", 16, 8, 64, s, true));
    }
    let pool = ThreadPool::new(12); // more threads than kv heads: n == 1 takes the decode kernel
    let mut checked = 0;
    for (i, (lname, heads, kvh, hd, st, lng)) in cases.iter().enumerate() {
        let name = format!("{lname}_{}{}", st.name, if *lng { "_long" } else { "" });
        let shape = HeadShape::new(*heads, *kvh, *hd);
        let (kv_dim, q_dim) = (shape.kv_dim(), shape.q_dim());
        let ctx = if *lng { 400 } else { 100 };
        let rows_n = if *lng { 300 } else { 40 };
        let mut g = Gen(Rng(0x9E3779B97F4A7C15u64 ^ ((i as u64 + 1) * 1000003) ^ *hd as u64));
        for _ in 0..8 {
            g.0.next();
        }
        let k = g.gauss(rows_n * kv_dim, 1.0);
        let v = g.gauss(rows_n * kv_dim, 1.0);
        let mut kv = KvCache::create_with(dt, 1, shape, ctx, 64, recent, rot);
        let step = if *lng { 60 } else { 24 };
        let mut p = 0;
        while p < rows_n {
            let m = step.min(rows_n - p);
            kv.store(0, p, &k[p * kv_dim..(p + m) * kv_dim], &v[p * kv_dim..(p + m) * kv_dim], m);
            p += m;
        }
        let sinks: Vec<f32> = (0..*heads).map(|h| (h as f32 - 1.5) * 1.7).collect();
        let scale = (1.0 / (*hd as f64).sqrt()) as f32;
        let opts = AttnOpts::new(st.window, scale, st.softcap).with_chunk(st.chunk).with_sinks(st.sinks.then_some(&sinks[..]));
        let calls: &[(usize, usize)] = if *lng { &[(4, 296), (1, 299)] } else { &[(6, 34), (1, 12), (1, 39)] };
        let mut got = Vec::new();
        for &(n, pos) in calls {
            let q = g.gauss(n * q_dim, 3.0);
            let mut att = vec![0f32; n * q_dim];
            kv.attention(&pool, 0, n, pos, &q, &mut att, &opts);
            got.extend_from_slice(&att);
        }
        let want = f32s(&c[&format!("{name}.att")]);
        assert_eq!(got.len(), want.len(), "{file} {name}");
        let bad = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert_eq!(bad, 0, "{file} {name}: {bad} of {} outputs differ from Java, worst {worst:e}", got.len());
        assert_eq!(kv.format().as_bytes(), &c[&format!("{name}.format")][..], "{file} {name} format");
        let hash = u64::from_le_bytes(c[&format!("{name}.hash")][..8].try_into().unwrap());
        assert_eq!(fnv(&save(&kv, rows_n)), hash, "{file} {name}: saved state differs from Java's");
        if !*lng {
            let s16 = save(&kv, 16);
            let h16 = u64::from_le_bytes(c[&format!("{name}.hash16")][..8].try_into().unwrap());
            assert_eq!(fnv(&s16), h16, "{file} {name}: saved state of 16 positions");
            let q = g.gauss(q_dim, 3.0);
            let mut a15 = vec![0f32; q_dim];
            kv.attention(&pool, 0, 1, 15, &q, &mut a15, &opts);
            assert_eq!(bits(&a15), bits(&f32s(&c[&format!("{name}.att15")])), "{file} {name} att15");
            if let Some(java_bytes) = c.get(&format!("{name}.state16")) {
                assert_eq!(&s16, java_bytes, "{file} {name}: state bytes");
                // a conversation saved by Java restores in Rust and continues with the same output
                let mut kv2 = KvCache::create_with(dt, 1, shape, ctx, 64, recent, rot);
                kv2.read(16, &mut &java_bytes[..]).unwrap();
                let mut b15 = vec![0f32; q_dim];
                kv2.attention(&pool, 0, 1, 15, &q, &mut b15, &opts);
                assert_eq!(bits(&b15), bits(&a15), "{file} {name}: restored from Java's bytes");
                assert_eq!(save(&kv2, 16), *java_bytes, "{file} {name}: a restored cache saves the same bytes");
                checked += 1;
            }
        }
    }
    assert!(checked >= 3, "{file}: only {checked} full states were compared");
}

#[test]
fn f32_matches_java() {
    run_kind("f32", KvDtype::F32, 0, false);
}

#[test]
fn f16_matches_java() {
    run_kind("f16", KvDtype::F16, 0, false);
}

#[test]
fn q8_matches_java() {
    run_kind("q8", KvDtype::Q8, 0, false);
}

#[test]
fn q8_with_rotated_keys_matches_java() {
    run_kind("q8rot", KvDtype::Q8, 0, true);
}

#[test]
fn q4_matches_java() {
    run_kind("q4", KvDtype::Q4, 0, false);
}

#[test]
fn q4_with_a_recent_window_matches_java() {
    run_kind("q4r5", KvDtype::Q4, 5, false);
}
