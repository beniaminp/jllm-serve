//! Attention speed of the CPU KV caches on the Qwen3-0.6B shapes (16 query heads, 8 kv heads, head size 128): the decode
//! step of one layer at several contexts, single thread and with the pool, and a 64-token prefill chunk at the end of the
//! same context, for each cache type.
//!
//!   cargo run --release -p jllm-cpu --example bench_attention -- [--threads N] [--ctx 1024,4096,16384]
//!                                                                [--dtypes f32,f16,q8,q8rot,q4] [--reps N]
//!
//! The decode column is milliseconds for one layer; a 28-layer model pays 28 times that per token. GB/s is the cache bytes
//! that step reads (`KvDtype::row_bytes` per key and value) per second: at long contexts decode attention is bound by
//! memory bandwidth, at short ones by the kernels. Java's numbers for the same shape (docs/07 §7.5, 4-core AVX-512 Xeon, f16
//! cache, one layer, decode at position 10 000: 2.35 ms, f32 1.6 ms; 64 tokens at position 6 000: 21 ms) are the reference.

use jllm_cpu::ThreadPool;
use jllm_cpu::kv::{AttnOpts, HeadShape, KvCache};
use jllm_kv::KvDtype;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn gauss(&mut self) -> f32 {
        (0..4).map(|_| (self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5).sum::<f32>() * 1.7
    }
}

fn arg<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(|s| s.as_str())
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn time_ms(reps: usize, mut f: impl FnMut()) -> f64 {
    f(); // warm up
    median((0..reps).map(|_| {
        let t = Instant::now();
        f();
        t.elapsed().as_secs_f64() * 1e3
    }).collect())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let threads: usize = arg(&args, "--threads").and_then(|s| s.parse().ok()).unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    let reps: usize = arg(&args, "--reps").and_then(|s| s.parse().ok()).unwrap_or(15);
    let ctxs: Vec<usize> = arg(&args, "--ctx").unwrap_or("1024,4096,16384").split(',').map(|s| s.trim().parse().unwrap()).collect();
    let dtypes: Vec<&str> = arg(&args, "--dtypes").unwrap_or("f32,f16,q8").split(',').collect();
    let shape = HeadShape::new(16, 8, 128);
    let (kvd, qd) = (shape.kv_dim(), shape.q_dim());
    let max_ctx = *ctxs.iter().max().unwrap();
    let mut rng = Rng(42);
    let k: Vec<f32> = (0..max_ctx * kvd).map(|_| rng.gauss()).collect();
    let v: Vec<f32> = (0..max_ctx * kvd).map(|_| rng.gauss()).collect();
    let q: Vec<f32> = (0..64 * qd).map(|_| rng.gauss() * 2.0).collect();
    let single = ThreadPool::new(1);
    let pool = ThreadPool::new(threads);
    let opts = AttnOpts::new(0, 1.0 / (128f32).sqrt(), 0.0);
    println!("Qwen3-0.6B shapes: 16/8 heads x 128, one layer; pool = {threads} threads");
    println!("{:<6} {:>6} | {:>10} {:>8} | {:>10} {:>8} | {:>12} {:>12}", "dtype", "ctx", "decode 1T", "GB/s", &format!("decode {threads}T"), "GB/s", "prefill64 1T", &format!("prefill64 {threads}T"));
    for name in &dtypes {
        let (dt, rot) = match *name {
            "f32" => (KvDtype::F32, false),
            "f16" => (KvDtype::F16, false),
            "q8" => (KvDtype::Q8, false),
            "q8rot" => (KvDtype::Q8, true),
            "q4" => (KvDtype::Q4, false),
            other => panic!("unknown dtype {other}"),
        };
        for &ctx in &ctxs {
            let mut kv = KvCache::create_with(dt, 1, shape, ctx, 64, if dt == KvDtype::Q4 { 128 } else { 0 }, rot);
            for p in (0..ctx).step_by(64) {
                let m = 64.min(ctx - p);
                kv.store(0, p, &k[p * kvd..(p + m) * kvd], &v[p * kvd..(p + m) * kvd], m);
            }
            let mut out = vec![0f32; 64 * qd];
            let bytes = 2.0 * ctx as f64 * dt.row_bytes(kvd, shape.kv_heads) as f64;
            let d1 = time_ms(reps, || kv.attention(&single, 0, 1, ctx - 1, &q[..qd], &mut out[..qd], &opts));
            let dn = time_ms(reps, || kv.attention(&pool, 0, 1, ctx - 1, &q[..qd], &mut out[..qd], &opts));
            let reps_p = (reps / 4).max(3);
            let p1 = time_ms(reps_p, || kv.attention(&single, 0, 64, ctx - 64, &q, &mut out, &opts));
            let pn = time_ms(reps_p, || kv.attention(&pool, 0, 64, ctx - 64, &q, &mut out, &opts));
            println!(
                "{:<6} {:>6} | {:>7.3} ms {:>8.1} | {:>7.3} ms {:>8.1} | {:>9.2} ms {:>9.2} ms",
                name, ctx, d1, bytes / d1 / 1e6, dn, bytes / dn / 1e6, p1, pn
            );
        }
    }
}
