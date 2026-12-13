//! Port of `kv/KvBlockCodec.java`: how the block files of the SSD tier store the rows of a block (docs/26 §26.2.4).
//!
//! The pool's own format as it is ([`Format::Native`]), or, for an f32 or f16 pool, **q8** (int8 values and an f32 scale per
//! head, the rows of `backend.kv-dtype=q8`) or **q4** (nibbles and a half scale per group of 32, the rows of q4): a quarter
//! or an eighth of the f32 bytes. A block is the canonical payload of [`KvStorage::save`](crate::KvStorage::save): for every
//! layer, for every position, the K row then the V row of `kv_dim` values, little endian.
//!
//! Both lossy formats rotate each head's row with the Walsh-Hadamard transform of [`q4::rotate`] before quantizing (and
//! rotate again, divided by the block size, after dequantizing): the rotation spreads a few large channels over the whole
//! head, which is what lets 8 or 4 bits suffice (docs/07 §7.13). It is applied to the values too: they are stored in this
//! format only to be read back into the pool, so nothing has to be rotated at attention time.
//!
//! A pool that already stores q8 (rotated keys) is stored as it is: re-quantizing would lose more for no saving.
//!
//! Rust differences: `encode` / `decode` take byte slices and do not advance anything (the caller knows the sizes); the
//! output is byte-identical to Java's (checked against block files Java wrote, `fixtures/kv/`).
#![forbid(unsafe_code)]

use crate::dtype::KvDtype;
use crate::q4;
use jllm_base::{Error, Result};
use jllm_formats::halves::{f16_to_f32, f32_to_f16};
use jllm_formats::javamath;
use std::fmt;

/// The on-disk row format (`KvBlockCodec.Format`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    Native,
    Q8,
    Q4,
}

impl Format {
    /// `Format.parse`: `native` / `off` / empty, `q8` / `int8`, `q4` / `int4` (any case, trimmed).
    pub fn parse(s: &str) -> Result<Format> {
        match s.trim().to_lowercase().as_str() {
            "native" | "off" | "" => Ok(Format::Native),
            "q8" | "int8" => Ok(Format::Q8),
            "q4" | "int4" => Ok(Format::Q4),
            _ => Err(Error::invalid(format!("must be native, q8 or q4, got '{s}'"))),
        }
    }
}

impl fmt::Display for Format {
    /// The lower-case name (`Format.toString`), which goes into the block files' fingerprint.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Format::Native => "native",
            Format::Q8 => "q8",
            Format::Q4 => "q4",
        })
    }
}

/// Encoder / decoder of whole blocks between the pool's canonical rows and a disk format.
#[derive(Clone, Debug)]
pub struct KvBlockCodec {
    layers: usize,
    tokens: usize,
    kv_heads: usize,
    head_dim: usize,
    kv_dim: usize,
    src: KvDtype,
    format: Format,
    src_row: usize,
    dst_row: usize,
}

impl KvBlockCodec {
    /// `src` is the pool's row type (f32 or f16; anything else is stored natively).
    pub fn new(format: Format, src: KvDtype, layers: usize, block_tokens: usize, kv_heads: usize, head_dim: usize) -> Self {
        let kv_dim = kv_heads * head_dim;
        let src_row = src.row_bytes(kv_dim, kv_heads);
        let usable = matches!(src, KvDtype::F32 | KvDtype::F16) && q4::supports(head_dim) && format != Format::Native;
        let format = if usable { format } else { Format::Native };
        let dst_row = match format {
            Format::Native => src_row,
            Format::Q8 => KvDtype::Q8.row_bytes(kv_dim, kv_heads),
            Format::Q4 => KvDtype::Q4.row_bytes(kv_dim, kv_heads),
        };
        KvBlockCodec { layers, tokens: block_tokens, kv_heads, head_dim, kv_dim, src, format, src_row, dst_row }
    }

    /// The format actually used (native when the pool's type or head width does not allow the asked one).
    pub fn format(&self) -> Format {
        self.format
    }

    pub fn identity(&self) -> bool {
        self.format == Format::Native
    }

    /// Bytes of one encoded block.
    pub fn encoded_bytes(&self) -> usize {
        self.layers * self.tokens * 2 * self.dst_row
    }

    /// Bytes of one block in the pool's format.
    pub fn native_bytes(&self) -> usize {
        self.layers * self.tokens * 2 * self.src_row
    }

    /// A description for the file fingerprint: blocks of another format are never read as this one.
    pub fn describe(&self) -> String {
        self.format.to_string()
    }

    /// Encodes `native_bytes()` bytes of `input` into the first `encoded_bytes()` bytes of `out`.
    pub fn encode(&self, input: &[u8], out: &mut [u8]) {
        let nb = self.native_bytes();
        assert!(input.len() >= nb && out.len() >= self.encoded_bytes(), "block codec buffers too small");
        if self.format == Format::Native {
            out[..nb].copy_from_slice(&input[..nb]);
            return;
        }
        let (kv_dim, hd, heads) = (self.kv_dim, self.head_dim, self.kv_heads);
        let mut row = vec![0f32; kv_dim];
        let mut nib = vec![0u8; kv_dim / 2];
        let mut sc = vec![0u16; kv_dim / q4::GROUP];
        let mut q = vec![0i8; kv_dim];
        let mut scales = vec![0f32; heads];
        let (mut ip, mut op) = (0, 0);
        for _ in 0..self.layers * self.tokens * 2 {
            self.read_row(&input[ip..ip + self.src_row], &mut row);
            ip += self.src_row;
            for h in 0..heads {
                q4::rotate(&mut row, h * hd, hd);
            }
            if self.format == Format::Q8 {
                // int8 values, then one f32 scale per head
                for h in 0..heads {
                    let mut max = 0f32;
                    for j in 0..hd {
                        max = javamath::max(max, javamath::abs(row[h * hd + j]));
                    }
                    let scale = KvDtype::q8_scale(max);
                    scales[h] = scale;
                    for j in 0..hd {
                        q[h * hd + j] = KvDtype::q8(row[h * hd + j], scale);
                    }
                }
                for v in &q {
                    out[op] = *v as u8;
                    op += 1;
                }
                for v in &scales {
                    out[op..op + 4].copy_from_slice(&v.to_le_bytes());
                    op += 4;
                }
            } else {
                // nibbles, then one half scale per group of 32
                q4::quantize(&row, 0, kv_dim, &mut nib, 0, &mut sc, 0);
                out[op..op + nib.len()].copy_from_slice(&nib);
                op += nib.len();
                for v in &sc {
                    out[op..op + 2].copy_from_slice(&v.to_le_bytes());
                    op += 2;
                }
            }
        }
        debug_assert_eq!(op, self.encoded_bytes());
    }

    /// The inverse of [`KvBlockCodec::encode`]: `encoded_bytes()` bytes of `input` into the first `native_bytes()` of
    /// `out`, in the pool's format.
    pub fn decode(&self, input: &[u8], out: &mut [u8]) {
        let eb = self.encoded_bytes();
        assert!(input.len() >= eb && out.len() >= self.native_bytes(), "block codec buffers too small");
        if self.format == Format::Native {
            out[..eb].copy_from_slice(&input[..eb]);
            return;
        }
        let (kv_dim, hd, heads) = (self.kv_dim, self.head_dim, self.kv_heads);
        let mut row = vec![0f32; kv_dim];
        let mut nib = vec![0u8; kv_dim / 2];
        let mut sc = vec![0u16; kv_dim / q4::GROUP];
        let mut scales = vec![0f32; heads];
        let inv = 1f32 / q4::block(hd) as f32;
        let (mut ip, mut op) = (0, 0);
        for _ in 0..self.layers * self.tokens * 2 {
            if self.format == Format::Q8 {
                let q = &input[ip..ip + kv_dim];
                ip += kv_dim;
                for s in scales.iter_mut() {
                    *s = f32::from_le_bytes(input[ip..ip + 4].try_into().unwrap());
                    ip += 4;
                }
                for h in 0..heads {
                    for j in 0..hd {
                        row[h * hd + j] = f32::from(q[h * hd + j] as i8) * scales[h];
                    }
                }
            } else {
                nib.copy_from_slice(&input[ip..ip + kv_dim / 2]);
                ip += kv_dim / 2;
                for s in sc.iter_mut() {
                    *s = u16::from_le_bytes([input[ip], input[ip + 1]]);
                    ip += 2;
                }
                q4::dequantize(&nib, 0, &sc, 0, kv_dim, &mut row, 0);
            }
            for h in 0..heads {
                // H.H = block.I: rotate again and divide
                q4::rotate(&mut row, h * hd, hd);
            }
            for v in row.iter_mut() {
                *v *= inv;
            }
            self.write_row(&row, &mut out[op..op + self.src_row]);
            op += self.src_row;
        }
    }

    fn read_row(&self, s: &[u8], row: &mut [f32]) {
        if self.src == KvDtype::F32 {
            for (j, v) in row.iter_mut().enumerate() {
                *v = f32::from_le_bytes(s[4 * j..4 * j + 4].try_into().unwrap());
            }
        } else {
            for (j, v) in row.iter_mut().enumerate() {
                *v = f16_to_f32(u16::from_le_bytes([s[2 * j], s[2 * j + 1]]));
            }
        }
    }

    fn write_row(&self, row: &[f32], d: &mut [u8]) {
        if self.src == KvDtype::F32 {
            for (j, v) in row.iter().enumerate() {
                d[4 * j..4 * j + 4].copy_from_slice(&v.to_le_bytes());
            }
        } else {
            for (j, v) in row.iter().enumerate() {
                d[2 * j..2 * j + 2].copy_from_slice(&f32_to_f16(*v).to_le_bytes());
            }
        }
    }
}
