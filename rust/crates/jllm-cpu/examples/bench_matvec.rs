//! Decode matvec speed per block type on the Qwen3-0.6B shapes (1024x1024, 3072x1024, 151936x1024), single thread and
//! with the pool, int8 and float paths, plus F32 / F16 / BF16 weights against the `gemm` crate.
//!
//!   cargo run --release -p jllm-cpu --example bench_matvec -- [--threads N] [--level avx2|avx-vnni|avx512-vnni|scalar]
//!                                                              [--types Q4_0,Q8_0G,...] [--shapes small|all] [--gemm]
//!
//! GB/s = weight bytes read per second (rows * bytes per row; the activation is cache resident). Memory bandwidth bounds
//! the 151936-row head; the 1024- and 3072-row matrices fit the caches, so they show kernel speed.

use jllm_cpu::int8::TYPES;
use jllm_cpu::{CpuMatmul, Level, ThreadPool};
use jllm_formats::halves::f32_to_f16;
use jllm_formats::{Bytes, QTensor, QTensorBuilder, QType};
use std::sync::Arc;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
}

fn fill_scales(t: QType, d: &mut [u8], rng: &mut Rng) {
    let h = f32_to_f16(0.01 + (rng.next() % 100) as f32 * 1e-4).to_le_bytes();
    let offs: &[usize] = match t {
        QType::Q4_0G | QType::Q8_0G | QType::IQ4_NL | QType::IQ4_XS | QType::Q5_0 => &[0],
        QType::Q4_1 | QType::Q5_1 | QType::Q4_K | QType::Q5_K => &[0, 2],
        QType::Q6_K => &[208],
        QType::Q3_K => &[108],
        QType::Q2_K => &[80, 82],
        _ => &[],
    };
    for o in offs {
        d[*o..*o + 2].copy_from_slice(&h);
    }
    if t == QType::MXFP4 {
        d[0] = 124;
    }
}

fn make(t: QType, rows: usize, cols: usize, rng: &mut Rng) -> QTensor {
    let bpr = cols / t.block_size();
    if t.scale_bytes() > 0 {
        let mut b = QTensorBuilder::new(t, rows, cols);
        for x in b.data_mut().iter_mut() {
            *x = rng.next() as u8;
        }
        for r in 0..rows {
            let so = b.scale_offset(r);
            for k in 0..bpr {
                b.data_mut()[so + 4 * k..so + 4 * k + 4].copy_from_slice(&0.02f32.to_le_bytes());
            }
        }
        return b.finish();
    }
    let mut d = vec![0u8; rows * bpr * t.block_bytes()];
    for x in d.iter_mut() {
        *x = rng.next() as u8;
    }
    if !matches!(t, QType::F16 | QType::BF16) {
        for blk in d.chunks_exact_mut(t.block_bytes()) {
            fill_scales(t, blk, rng);
        }
    } else {
        // small finite halves
        for c in d.chunks_exact_mut(2) {
            let v = ((rng.next() % 2000) as f32 - 1000.0) * 1e-3;
            let h = if t == QType::F16 { f32_to_f16(v) } else { (v.to_bits() >> 16) as u16 };
            c.copy_from_slice(&h.to_le_bytes());
        }
    }
    QTensor::mapped(t, rows, cols, Bytes::from_vec(d)).unwrap()
}

/// Best-of time of `f` over at least 0.25 s (and 3 runs).
fn best(mut f: impl FnMut()) -> f64 {
    f();
    let start = Instant::now();
    let mut best = f64::MAX;
    let mut runs = 0;
    while runs < 3 || start.elapsed().as_secs_f64() < 0.25 {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
        runs += 1;
    }
    best
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let threads: usize = arg("--threads").and_then(|v| v.parse().ok()).unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    let level = arg("--level").map_or(Level::active(), |n| *Level::ALL.iter().find(|l| l.name() == n).expect("unknown level"));
    assert!(level.supported(), "{level} is not supported here");
    let want: Option<Vec<String>> = arg("--types").map(|v| v.split(',').map(|s| s.to_string()).collect());
    let shapes: Vec<(usize, usize)> = if arg("--shapes").as_deref() == Some("small") {
        vec![(1024, 1024), (3072, 1024)]
    } else {
        vec![(1024, 1024), (3072, 1024), (151936, 1024)]
    };
    let one = Arc::new(ThreadPool::new(1));
    let many = Arc::new(ThreadPool::new(threads));
    println!("level {level}, pool {threads} threads; GB/s of weight bytes (best of >= 3 runs)");
    println!("{:<8} {:>14} {:>9} {:>9} {:>9} {:>9}", "type", "shape", "int8 1T", "int8 NT", "float 1T", "float NT");
    let mut types: Vec<QType> = TYPES.to_vec();
    types.extend([QType::F16, QType::BF16]);
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for t in types {
        if want.as_ref().is_some_and(|w| !w.iter().any(|n| n == t.name())) {
            continue;
        }
        for &(rows, cols) in &shapes {
            let w = make(t, rows, cols, &mut rng);
            let bytes = (rows * w.blocks_per_row() * (t.block_bytes() + t.scale_bytes())) as f64;
            let x: Vec<f32> = (0..cols).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.02).collect();
            let mut out = vec![0f32; rows];
            let mut cell = |pool: &Arc<ThreadPool>, int8: bool| -> String {
                let mut mm = CpuMatmul::with_level(pool.clone(), int8, false, level);
                if int8 && !mm.use_int8(&w) {
                    return "-".into();
                }
                let s = best(|| mm.mul(&w, &x, &mut out, 1, false));
                format!("{:.1}", bytes / s / 1e9)
            };
            let (a, b, c, d) = (cell(&one, true), cell(&many, true), cell(&one, false), cell(&many, false));
            println!("{:<8} {:>14} {:>9} {:>9} {:>9} {:>9}", t.name(), format!("{rows}x{cols}"), a, b, c, d);
        }
    }
    if args.iter().any(|a| a == "--gemm") {
        gemm_compare(&one, &many, &shapes);
    }
}

/// F32 weights: the matvec of this crate (row dots on the pool) against `gemm` with n = 1, single thread and parallel.
fn gemm_compare(one: &Arc<ThreadPool>, many: &Arc<ThreadPool>, shapes: &[(usize, usize)]) {
    println!("\nF32 weights, matvec: jllm-cpu 8-lane row dots vs gemm (GB/s of weight bytes)");
    println!("{:>14} {:>10} {:>10} {:>10} {:>10}", "shape", "dot 1T", "dot NT", "gemm 1T", "gemm NT");
    for &(rows, cols) in shapes {
        let w: Vec<f32> = (0..rows * cols).map(|i| ((i * 7919 % 2003) as f32 - 1000.0) * 1e-3).collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.02).collect();
        let mut y = vec![0f32; rows];
        let bytes = (rows * cols * 4) as f64;
        let mut dotrun = |pool: &Arc<ThreadPool>| {
            let yp = y.as_mut_ptr() as usize;
            let s = best(|| {
                pool.for_range(rows, 16, |r0, r1| {
                    for r in r0..r1 {
                        let v = jllm_cpu::vector::dot(&w[r * cols..(r + 1) * cols], &x);
                        // SAFETY: each task writes its own rows
                        unsafe { *(yp as *mut f32).add(r) = v };
                    }
                })
            });
            bytes / s / 1e9
        };
        let (d1, dn) = (dotrun(one), dotrun(many));
        let mut gem = |par: gemm::Parallelism| {
            let s = best(|| unsafe {
                // y (rows x 1) = w (rows x cols, row major) * x (cols x 1)
                gemm::gemm(
                    rows, 1, cols, y.as_mut_ptr(), rows as isize, 1, false, w.as_ptr(), 1, cols as isize, x.as_ptr(),
                    cols as isize, 1, 0.0, 1.0, false, false, false, par,
                )
            });
            bytes / s / 1e9
        };
        let (g1, gn) = (gem(gemm::Parallelism::None), gem(gemm::Parallelism::Rayon(many.threads())));
        // gemm single-threaded inside the pool's tasks (what CpuMatmul would do: the engine owns the threads)
        let yp = y.as_mut_ptr() as usize;
        let s = best(|| {
            many.for_range(rows, 64, |r0, r1| unsafe {
                gemm::gemm(
                    r1 - r0, 1, cols, (yp as *mut f32).add(r0), (r1 - r0) as isize, 1, false, w.as_ptr().add(r0 * cols), 1,
                    cols as isize, x.as_ptr(), cols as isize, 1, 0.0, 1.0, false, false, false, gemm::Parallelism::None,
                )
            })
        });
        let gp = bytes / s / 1e9;
        println!("{:>14} {:>10.1} {:>10.1} {:>10.1} {:>10.1}   gemm-in-pool {:.1}", format!("{rows}x{cols}"), d1, dn, g1, gn, gp);
    }
}
