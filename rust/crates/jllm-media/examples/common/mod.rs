//! Shared helpers of the media parity examples (`diffusion_compare`, `video_compare`, `wan_compare`).
//!
//! The reference files are the little-endian raw files written by `scripts/diffusion/reference*.py`; the comparison
//! limits come from the environment variable `JLLM_COMPARE_TOL` (`stage=limit,...`, the Rust counterpart of Java's
//! `-Dcompare.tol=...`), and `JLLM_COMPARE_QUIET=true` silences the per-stage lines (`-Dcompare.quiet`).
#![allow(dead_code)]

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use jllm_base::{Error, Result, Value, json};

pub fn read_f32(path: &Path) -> Result<Vec<f32>> {
    let bytes = fs::read(path)?;
    if bytes.len() % 4 != 0 {
        return Err(Error::invalid(format!("{}: {} bytes is not a float32 array", path.display(), bytes.len())));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

pub fn read_i32(path: &Path) -> Result<Vec<i32>> {
    let bytes = fs::read(path)?;
    if bytes.len() % 4 != 0 {
        return Err(Error::invalid(format!("{}: {} bytes is not an int32 array", path.display(), bytes.len())));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

pub fn read_json(path: &Path) -> Result<Value> {
    json::parse(&fs::read_to_string(path)?)
}

pub fn has(dir: &Path, name: &str) -> bool {
    dir.join(name).is_file()
}

/// `(max |diff|, mean |diff|, max |ref|)`, as `DiffusionCompare.diff`.
pub fn diff(got: &[f32], want: &[f32]) -> Result<(f64, f64, f64)> {
    if got.len() != want.len() {
        return Err(Error::invalid(format!("length {} vs {}", got.len(), want.len())));
    }
    let mut max = 0f64;
    let mut sum = 0f64;
    let mut rf = 0f64;
    for (&g, &w) in got.iter().zip(want) {
        let d = (f64::from(g) - f64::from(w)).abs();
        max = max.max(d);
        sum += d;
        rf = rf.max(f64::from(w).abs());
    }
    Ok((max, sum / got.len().max(1) as f64, rf))
}

/// `DiffusionCompare.psnr`: the two signals are pixels in -1..1, clamped after `x/2 + 0.5`.
pub fn psnr(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 99.0;
    }
    let mut mse = 0f64;
    for i in 0..n {
        let x = f64::from((a[i] / 2.0 + 0.5).clamp(0.0, 1.0));
        let y = f64::from((b[i] / 2.0 + 0.5).clamp(0.0, 1.0));
        mse += (x - y) * (x - y);
    }
    mse /= n as f64;
    if mse == 0.0 { 99.0 } else { 10.0 * (1.0 / mse).log10() }
}

/// `[B, C, H, W]` (PyTorch) to `[B, H, W, C]`.
pub fn nchw_to_nhwc(a: &[f32], b: usize, c: usize, h: usize, w: usize) -> Vec<f32> {
    let mut o = vec![0f32; a.len()];
    for n in 0..b {
        for ch in 0..c {
            for p in 0..h * w {
                o[(n * h * w + p) * c + ch] = a[(n * c + ch) * h * w + p];
            }
        }
    }
    o
}

/// `[B, C, F, h, w]` (PyTorch's video layout) to `[B·F, h·w, C]`.
pub fn bcfhw_to_bfhwc(a: &[f32], b: usize, c: usize, f: usize, hw: usize) -> Vec<f32> {
    let mut o = vec![0f32; a.len()];
    for n in 0..b {
        for ch in 0..c {
            for fr in 0..f {
                for p in 0..hw {
                    o[((n * f + fr) * hw + p) * c + ch] = a[((n * c + ch) * f + fr) * hw + p];
                }
            }
        }
    }
    o
}

/// `[B=1, C, F, H, W]` (PyTorch) to `[F, H, W, C]`.
pub fn ncfhw_to_fhwc(a: &[f32], c: usize, f: usize, h: usize, w: usize) -> Vec<f32> {
    let mut o = vec![0f32; a.len()];
    for ch in 0..c {
        for fr in 0..f {
            for p in 0..h * w {
                o[(fr * h * w + p) * c + ch] = a[(ch * f + fr) * h * w + p];
            }
        }
    }
    o
}

/// The stage comparator of `DiffusionCompare`: prints one line per stage and counts failures beyond the limits.
pub struct Comparator {
    limits: HashMap<String, f64>,
    pub failures: usize,
    quiet: bool,
}

impl Comparator {
    pub fn from_env() -> Result<Comparator> {
        let tol = std::env::var("JLLM_COMPARE_TOL").unwrap_or_default();
        let mut limits = HashMap::new();
        if !tol.trim().is_empty() {
            for kv in tol.split(',') {
                let (k, v) = kv
                    .split_once('=')
                    .ok_or_else(|| Error::invalid(format!("compare.tol: expected stage=limit, got '{kv}'")))?;
                let lim: f64 = v
                    .trim()
                    .parse()
                    .map_err(|_| Error::invalid(format!("compare.tol: not a number in '{kv}'")))?;
                limits.insert(k.trim().to_string(), lim);
            }
        }
        let quiet = std::env::var("JLLM_COMPARE_QUIET")
            .is_ok_and(|v| v.eq_ignore_ascii_case("true") || v == "1");
        Ok(Comparator { limits, failures: 0, quiet })
    }

    pub fn say(&self, line: &str) {
        if !self.quiet {
            println!("{line}");
        }
    }

    /// `DiffusionCompare.report`: compares the largest absolute difference relative to the largest reference value.
    pub fn report(&mut self, stage: &str, got: &[f32], want: &[f32]) -> Result<()> {
        let (max, mean, rf) = diff(got, want)?;
        let rel = max / rf.max(1e-12);
        let lim = self.limits.get(stage).copied();
        let ok = lim.is_none_or(|l| rel <= l);
        let suffix = match lim {
            None => String::new(),
            Some(l) if ok => format!("  ok (<= {l})"),
            Some(l) => format!("  FAIL (limit {l})"),
        };
        self.say(&format!(
            "{stage:<14} max |diff| {max:.3e}  mean |diff| {mean:.3e}  max |ref| {rf:.3e}  relative max {rel:.3e}{suffix}"
        ));
        if !ok {
            println!(
                "FAIL {stage}: relative max difference {rel:.3e} exceeds {:.3e}",
                lim.unwrap_or(f64::INFINITY)
            );
            self.failures += 1;
        }
        Ok(())
    }
}
