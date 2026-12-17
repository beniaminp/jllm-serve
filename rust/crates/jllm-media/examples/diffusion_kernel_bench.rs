//! Port of `diffusion/KernelBench.java`: times the big operations alone at the sizes of a Stable Diffusion UNet at
//! 512x512 (a linear layer, a 3x3 convolution, attention and group norm), reporting GFLOP/s or GB/s.
//!
//! `cargo run --release -p jllm-media --example diffusion_kernel_bench -- [f32] [iterations] [sections]`
//!
//! The Java program defaults to the Metal backend in float16; this port is the CPU float32 device (`CpuOps`), the
//! reference implementation. Other precisions are refused rather than faked.

use std::hint::black_box;
use std::time::Instant;

use jllm_media::diffusion::{Act, CpuOps, Kind, Ops, Rng};

fn rand(seed: i64, n: usize) -> Vec<f32> {
    Rng::new(seed).normal(n).into_iter().map(|v| v * 0.1).collect()
}

fn time<F: FnMut()>(iters: usize, mut op: F) -> f64 {
    op();
    op();
    let t0 = Instant::now();
    for _ in 0..iters {
        op();
    }
    t0.elapsed().as_secs_f64() / iters as f64
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let precision = args.first().map(String::as_str).unwrap_or("f32");
    if precision != "f32" {
        eprintln!("precision {precision} is not available on the CPU device (only f32)");
        std::process::exit(2);
    }
    let iters: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(20);
    let only = args.get(2).map(String::as_str).unwrap_or("linear,conv,attention,groupnorm");
    let ops = CpuOps::new();
    let mut seed = 1i64;
    let mut next_seed = || {
        seed += 1;
        seed
    };

    for s in if only.contains("linear") {
        &[[4096usize, 1280, 1280], [4096, 320, 320], [1024, 5120, 1280], [16384, 320, 1280]][..]
    } else {
        &[][..]
    } {
        let (rows, k, n) = (s[0], s[1], s[2]);
        let x = ops.upload(rand(next_seed(), rows * k), &[rows, k]).unwrap();
        let w = ops.matrix(rand(next_seed(), n * k), Kind::Linear, &[n, k]).unwrap();
        let sec = time(iters, || {
            let y = ops.linear(&x, &w, None, None, Act::None).unwrap();
            black_box(&y);
        });
        println!(
            "linear {rows:5} x {k:4} x {n:4}: {:7.2} ms  {:7.1} GFLOP/s",
            sec * 1e3,
            2.0 * rows as f64 * n as f64 * k as f64 / sec / 1e9
        );
    }

    for s in if only.contains("conv") {
        &[
            [64usize, 64, 320, 320],
            [32, 32, 640, 640],
            [16, 16, 1280, 1280],
            [128, 128, 512, 512],
            [256, 256, 256, 256],
            [512, 512, 128, 128],
        ][..]
    } else {
        &[][..]
    } {
        let (h, wd, ci, co) = (s[0], s[1], s[2], s[3]);
        let x = ops.upload(rand(next_seed(), h * wd * ci), &[1, h, wd, ci]).unwrap();
        // matrix() takes the final [Cout, kh, kw, Cin] layout
        let w = ops.matrix(rand(next_seed(), co * 9 * ci), Kind::Conv, &[co, 3, 3, ci]).unwrap();
        let it = iters.max(3) / 4;
        let sec = time(it, || {
            let y = ops
                .conv2d(&x, &w, None, 1, 1, 1, 1, 1, None, None)
                .unwrap();
            black_box(&y);
        });
        println!(
            "conv3x3 {h:3}x{wd:3} c={ci:4}->{co:4}: {:7.2} ms  {:7.1} GFLOP/s",
            sec * 1e3,
            2.0 * h as f64 * wd as f64 * ci as f64 * co as f64 * 9.0 / sec / 1e9
        );
    }

    for s in if only.contains("attention") {
        &[
            [4096usize, 4096, 5, 64],
            [1024, 1024, 10, 64],
            [4096, 77, 5, 64],
            [4096, 4096, 8, 40],
            [4096, 32, 5, 64],
            [4096, 64, 5, 64],
            [4096, 128, 5, 64],
            [4096, 512, 5, 64],
            [256, 77, 5, 64],
        ][..]
    } else {
        &[][..]
    } {
        let (lq, lk, heads, hd) = (s[0], s[1], s[2], s[3]);
        let dm = heads * hd;
        let q = ops.upload(rand(next_seed(), lq * dm), &[1, lq, dm]).unwrap();
        let k = ops.upload(rand(next_seed(), lk * dm), &[1, lk, dm]).unwrap();
        let v = ops.upload(rand(next_seed(), lk * dm), &[1, lk, dm]).unwrap();
        let it = iters.max(3) / 4;
        let sec = time(it, || {
            let y = ops.attention(&q, &k, &v, heads, false).unwrap();
            black_box(&y);
        });
        println!(
            "attention lq={lq:4} lk={lk:4} heads={heads:2} hd={hd:2}: {:7.2} ms  {:7.1} GFLOP/s",
            sec * 1e3,
            4.0 * lq as f64 * lk as f64 * dm as f64 / sec / 1e9
        );
    }

    for s in if only.contains("groupnorm") {
        &[[64usize, 64, 320], [256, 256, 256], [512, 512, 128]][..]
    } else {
        &[][..]
    } {
        let (h, wd, c) = (s[0], s[1], s[2]);
        let x = ops.upload(rand(next_seed(), h * wd * c), &[1, h, wd, c]).unwrap();
        let g = ops.vector(vec![1f32; c], &[c]).unwrap();
        let it = iters.max(3) / 4;
        let sec = time(it, || {
            let y = ops.group_norm(&x, &g, &g, 32, 1e-5, true).unwrap();
            black_box(&y);
        });
        let bytes = 4.0 * h as f64 * wd as f64 * c as f64 * 2.0;
        println!(
            "groupnorm {h:3}x{wd:3} c={c:4}: {:7.2} ms  {:6.1} GB/s",
            sec * 1e3,
            bytes / sec / 1e9
        );
    }
}
