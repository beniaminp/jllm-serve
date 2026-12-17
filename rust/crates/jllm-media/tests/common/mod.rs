//! Shared helpers of the integration tests: fixture paths, JSON and little-endian readers.
#![allow(dead_code)]

pub mod video_webp;

use jllm_base::{json, Value};
use std::path::PathBuf;

/// `rust/fixtures/media/<sub>`
pub fn dir(sub: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/media").join(sub)
}

pub fn read(sub: &str, name: &str) -> Vec<u8> {
    let p = dir(sub).join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

pub fn json_file(sub: &str, name: &str) -> Value {
    json::parse(std::str::from_utf8(&read(sub, name)).unwrap()).unwrap()
}

pub fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

pub fn f64s(b: &[u8]) -> Vec<f64> {
    b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "lengths differ");
    a.iter().zip(b).map(|(x, y)| f64::from(*x - *y).abs()).fold(0.0, f64::max)
}
