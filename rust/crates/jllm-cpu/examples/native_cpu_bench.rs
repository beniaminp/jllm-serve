//! Port of `cpu/NativeCpuBench.java`: single-thread row kernels per dispatch level and float row dots for one
//! `TYPE rows cols`, then one-token matmuls of `CpuMatmul` on the pool (int8 vs float).
//!
//!   cargo run --release -p jllm-cpu --example native_cpu_bench -- TYPE [rows] [cols] [threads] [rounds]
//!
//! Defaults are Java's: 2048 rows, 1024 columns, all processors, 60 rounds. Times are best / median in
//! microseconds, exactly like Java's output; the int8 columns are the individual [`Level`]s available on this CPU
//! (the Java program also has a `java-int8` column from the JDK kernels, which this port does not have because the
//! Rust engine always uses its own kernels).

use jllm_cpu::int8::{self, TYPES};
use jllm_cpu::{Activation, CpuMatmul, Level, ThreadPool};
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
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn gauss(&mut self) -> f32 {
        (0..4).map(|_| self.unit() - 0.5).sum::<f32>() * 1.7
    }
}

fn fill_random(t: QType, blk: &mut [u8], rng: &mut Rng) {
    let h = |v: f32| f32_to_f16(v).to_le_bytes();
    match t {
        QType::F16 => {
            for c in blk.chunks_exact_mut(2) {
                c.copy_from_slice(&h(rng.gauss()));
            }
        }
        QType::BF16 => {
            for c in blk.chunks_exact_mut(2) {
                c.copy_from_slice(&((rng.gauss().to_bits() >> 16) as u16).to_le_bytes());
            }
        }
        _ => {
            for b in blk.iter_mut() {
                *b = rng.next() as u8;
            }
            match t {
                QType::IQ4_NL => {
                    // generic random bytes are fine: every nibble indexes the 16-entry table
                }
                QType::MXFP4 => blk[0] = 124,
                QType::Q4_0G | QType::Q8_0G | QType::Q5_0 | QType::IQ4_XS => blk[..2].copy_from_slice(&h(0.02)),
                QType::Q4_1 | QType::Q5_1 | QType::Q4_K | QType::Q5_K => {
                    blk[..2].copy_from_slice(&h(0.02));
                    blk[2..4].copy_from_slice(&h(0.01));
                }
                QType::Q6_K => blk[208..210].copy_from_slice(&h(0.02)),
                QType::Q3_K => blk[108..110].copy_from_slice(&h(0.02)),
                QType::Q2_K => {
                    blk[80..82].copy_from_slice(&h(0.02));
                    blk[82..84].copy_from_slice(&h(0.01));
                }
                _ => {}
            }
        }
    }
}

fn make(t: QType, rows: usize, cols: usize, rng: &mut Rng) -> QTensor {
    let bpr = cols / t.block_size();
    if t.scale_bytes() > 0 {
        let mut b = QTensorBuilder::new(t, rows, cols);
        for r in 0..rows {
            let o = b.row_offset(r);
            let len = bpr * t.block_bytes();
            // block bytes: use the same layouts as the GGUF test data for the engine types
            match t {
                QType::Q4_0 => {
                    for v in &mut b.data_mut()[o..o + len] {
                        *v = rng.next() as u8;
                    }
                }
                QType::Q8_0 => {
                    for i in 0..bpr {
                        for x in &mut b.data_mut()[o + i * 32..o + (i + 1) * 32] {
                            *x = rng.next() as u8;
                        }
                    }
                }
                QType::Q2_K => {
                    // Q2_K has its f16 scales in the blocks (see q2k.rs): random bytes are decoded with the scalar
                    // decoder for the float path; mask the scales to small finite halves.
                    for i in 0..bpr {
                        let blk = &mut b.data_mut()[o + i * t.block_bytes()..o + (i + 1) * t.block_bytes()];
                        for x in blk.iter_mut() {
                            *x = rng.next() as u8;
                        }
                        blk[80..82].copy_from_slice(&f32_to_f16(0.02).to_le_bytes());
                        blk[82..84].copy_from_slice(&f32_to_f16(0.01).to_le_bytes());
                    }
                }
                QType::Q6_K => {
                    for i in 0..bpr {
                        let blk = &mut b.data_mut()[o + i * t.block_bytes()..o + (i + 1) * t.block_bytes()];
                        for x in blk.iter_mut() {
                            *x = rng.next() as u8;
                        }
                        blk[208..210].copy_from_slice(&f32_to_f16(0.02).to_le_bytes());
                    }
                }
                _ => {
                    for x in &mut b.data_mut()[o..o + len] {
                        *x = rng.next() as u8;
                    }
                }
            }
            let so = b.scale_offset(r);
            for k in 0..bpr {
                b.data_mut()[so + 4 * k..so + 4 * k + 4].copy_from_slice(&0.02f32.to_le_bytes());
            }
        }
        return b.finish();
    }
    let mut d = vec![0u8; rows * bpr * t.block_bytes()];
    for (bi, blk) in d.chunks_exact_mut(t.block_bytes()).enumerate() {
        fill_random(t, blk, rng);
        let _ = bi;
    }
    QTensor::mapped(t, rows, cols, Bytes::from_vec(d)).unwrap()
}

fn time_us(name: &str, rounds: usize, mut f: impl FnMut()) -> String {
    let until = Instant::now() + std::time::Duration::from_secs(3);
    let mut i = 0;
    while i < 20 || Instant::now() < until {
        f();
        i += 1;
    }
    let mut t = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let a = Instant::now();
        f();
        t.push(a.elapsed().as_micros() as f64);
    }
    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
    format!("  {} {:.0} / {:.0}", name, t[0], t[rounds / 2])
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: native_cpu_bench TYPE [rows] [cols] [threads] [rounds]");
        std::process::exit(2);
    }
    let t = TYPES
        .iter()
        .copied()
        .chain([QType::F16, QType::BF16])
        .find(|q| q.name().eq_ignore_ascii_case(&args[0]))
        .unwrap_or_else(|| {
            eprintln!("unknown type {}", args[0]);
            std::process::exit(2);
        });
    let rows: usize = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(2048);
    let cols: usize = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(1024);
    let threads: usize = args
        .get(3)
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
    let rounds: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(60);
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let w = make(t, rows, cols, &mut rng);
    let mut x = vec![0f32; cols];
    for v in x.iter_mut() {
        *v = rng.gauss();
    }
    let mut out = vec![0f32; rows];
    let one = Arc::new(ThreadPool::new(1));
    let many = Arc::new(ThreadPool::new(threads));
    let mut line = format!("{:<6} {}x{} 1 thread  ", t.name(), rows, cols);
    if int8::supports(&w) {
        let mut act = Activation::new();
        act.quantize(&x);
        for level in Level::ALL {
            if !level.supported() || !int8::has_kernel(level, t) {
                continue;
            }
            let mut run = || int8::dot_rows(level, &w, 0, rows, &act, 0, &mut out, false);
            line.push_str(&time_us(level.name(), rounds, &mut run));
        }
    }
    let mut fm = CpuMatmul::new(one.clone(), false, false);
    line.push_str(&time_us("float", rounds, || fm.mul(&w, &x, &mut out, 1, false)));
    println!("{line}");

    let mut i8m = CpuMatmul::with_level(many.clone(), true, false, Level::active());
    let mut f32m = CpuMatmul::with_level(many.clone(), false, false, Level::active());
    let mut second = format!("{:<6} {}x{} {} threads", t.name(), rows, cols, threads);
    if int8::supports(&w) {
        second.push_str(&time_us("int8", rounds, || i8m.mul(&w, &x, &mut out, 1, false)));
    }
    second.push_str(&time_us("float", rounds, || f32m.mul(&w, &x, &mut out, 1, false)));
    println!("{second}");
}
