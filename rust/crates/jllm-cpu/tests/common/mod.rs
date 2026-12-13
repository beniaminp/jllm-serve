//! Shared test helpers: a small RNG, random weight tensors of every int8 type, fixture readers.
#![allow(dead_code)]

use jllm_formats::halves::f32_to_f16;
use jllm_formats::{Bytes, QTensor, QTensorBuilder, QType};

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        (self.next() >> 11) % n
    }
    pub fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn gauss(&mut self) -> f32 {
        (0..4).map(|_| self.unit() - 0.5).sum::<f32>() * 1.7
    }
}

fn put_f16(b: &mut [u8], off: usize, v: f32) {
    b[off..off + 2].copy_from_slice(&f32_to_f16(v).to_le_bytes());
}

/// Offsets of the f16 scale fields (and the e8m0 byte of MXFP4) inside a block of each type.
fn scale_fields(t: QType) -> &'static [usize] {
    match t {
        QType::Q4_0G | QType::Q8_0G | QType::IQ4_NL | QType::IQ4_XS | QType::Q5_0 => &[0],
        QType::Q4_1 | QType::Q5_1 | QType::Q4_K | QType::Q5_K => &[0, 2],
        QType::Q6_K => &[208],
        QType::Q3_K => &[108],
        QType::Q2_K => &[80, 82],
        _ => &[],
    }
}

/// A tensor of random block bytes. `unit`: every scale is exactly 1 (so that, with small integers as activations, every
/// intermediate float is an exact integer and any summation order gives the same bits); otherwise scales are random and
/// small.
pub fn random_tensor(t: QType, rows: usize, cols: usize, rng: &mut Rng, unit: bool) -> QTensor {
    let bpr = cols / t.block_size();
    if t.scale_bytes() > 0 {
        let mut b = QTensorBuilder::new(t, rows, cols);
        for r in 0..rows {
            let o = b.row_offset(r);
            for i in 0..bpr * t.block_bytes() {
                b.data_mut()[o + i] = rng.next() as u8;
            }
            let so = b.scale_offset(r);
            for k in 0..bpr {
                let v = if unit { 1.0 } else { 0.002 + rng.unit() * 0.05 };
                b.data_mut()[so + 4 * k..so + 4 * k + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        return b.finish();
    }
    let mut d = vec![0u8; rows * bpr * t.block_bytes()];
    for x in d.iter_mut() {
        *x = rng.next() as u8;
    }
    for blk in d.chunks_exact_mut(t.block_bytes()) {
        for &f in scale_fields(t) {
            put_f16(blk, f, if unit { 1.0 } else { 0.002 + rng.unit() * 0.05 });
        }
        if t == QType::MXFP4 {
            blk[0] = if unit { 128 } else { 120 + rng.below(10) as u8 };
        }
    }
    QTensor::mapped(t, rows, cols, Bytes::from_vec(d)).unwrap()
}

/// Activation floats whose quantization is exact (`d = 1`): the first element of each block is 127, the others integers in
/// `[-lim, lim]`.
pub fn exact_activation(n: usize, lim: i64, rng: &mut Rng) -> Vec<f32> {
    let mut x: Vec<f32> = (0..n).map(|_| (rng.below(2 * lim as u64 + 1) as i64 - lim) as f32).collect();
    for b in 0..n / 32 {
        x[b * 32] = 127.0;
    }
    x
}

pub fn gaussian(n: usize, rng: &mut Rng) -> Vec<f32> {
    (0..n).map(|_| rng.gauss()).collect()
}

pub fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

use std::collections::HashMap;
use std::path::PathBuf;

pub fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/cpu")
}

/// Reads a `GenCpuFixtures` container: repeated `[u32 name len][name][u32 len][bytes]`, little endian.
pub fn read_container(file: &str) -> HashMap<String, Vec<u8>> {
    let b = std::fs::read(fixture_dir().join(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
    let mut m = HashMap::new();
    let mut p = 0;
    let u32at = |p: usize| u32::from_le_bytes(b[p..p + 4].try_into().unwrap()) as usize;
    while p < b.len() {
        let n = u32at(p);
        let name = String::from_utf8(b[p + 4..p + 4 + n].to_vec()).unwrap();
        p += 4 + n;
        let l = u32at(p);
        m.insert(name, b[p + 4..p + 4 + l].to_vec());
        p += 4 + l;
    }
    m
}

pub fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

pub fn i32s(b: &[u8]) -> Vec<i32> {
    b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
}
