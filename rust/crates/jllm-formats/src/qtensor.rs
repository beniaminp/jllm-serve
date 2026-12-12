//! Port of model/QTensor.java: a block-quantized 2-D weight matrix `[rows, cols]`.
//!
//! Layout of [`QTensor::data`]: all quantized blocks row-major, then (64-byte aligned) all f32 block scales, padded to
//! a multiple of [`PAGE`]. The buffer is page aligned so the Metal backend can wrap it without copying (Apple Silicon
//! has unified memory), and so it can be stored verbatim in the quantized cache file (`QuantFile`, package M3: the
//! layout functions [`scales_offset`], [`byte_size`], [`align`], [`blocks_per_row`] are public for it).
//!
//! ```text
//!   Q4_0, rows = 2, cols = 64  (2 blocks of 32 per row, 16 bytes each, f32 scale per block)
//!   0        32       64                     scales_offset = 64        80           16384
//!   | r0 b0  | r0 b1  | r1 b0 | r1 b1 |        | s(0,0) s(0,1) s(1,0) s(1,1) | ...zero padding... |
//! ```
//!
//! Several logical matrices can be stacked in one tensor (e.g. all experts of a MoE layer): rows are contiguous, so
//! sub-matrix `e` with `R` rows is rows `[e*R, (e+1)*R)`.
//!
//! GGUF views ([`QTensor::mapped`]) are different: exactly `rows * cols / block_size * block_bytes` bytes, no scale
//! region and no padding, at any alignment.
#![forbid(unsafe_code)]

use crate::bytes::{AlignedBuf, Bytes};
use crate::javamath;
use crate::qtype::QType;
use crate::{ggml, q2k, q6k};
use jllm_base::{Error, Result};
use std::sync::Arc;

/// Apple Silicon uses 16 KiB pages; 16 KiB alignment is also fine everywhere else.
pub const PAGE: usize = 16384;

/// Alignment of the scale region inside a tensor.
pub const SCALE_ALIGN: usize = 64;

/// Rounds `v` up to a multiple of `a`.
pub const fn align(v: usize, a: usize) -> usize {
    v.div_ceil(a) * a
}

/// Blocks per row; a Q2_K / Q6_K row that is not a multiple of 256 ends with a partial super-block.
pub const fn blocks_per_row(t: QType, cols: usize) -> usize {
    cols.div_ceil(t.block_size())
}

/// Byte offset of the scale region of a `rows x cols` tensor of `t` (the end of the blocks, 64-byte aligned).
pub const fn scales_offset(t: QType, rows: usize, cols: usize) -> usize {
    align(rows * blocks_per_row(t, cols) * t.block_bytes(), SCALE_ALIGN)
}

/// Total bytes of the buffer holding a `rows x cols` tensor of `t` in the engine's page-padded layout.
pub const fn byte_size(t: QType, rows: usize, cols: usize) -> usize {
    align(scales_offset(t, rows, cols) + rows * blocks_per_row(t, cols) * t.scale_bytes(), PAGE)
}

/// The two views of a [split](QTensor::split) tensor.
#[derive(Clone, Debug)]
struct Split {
    first: QTensor,
    second: QTensor,
    interleave: usize,
}

#[derive(Clone, Debug)]
pub struct QTensor {
    qtype: QType,
    rows: usize,
    cols: usize,
    data: Bytes,
    scales_offset: usize,
    split: Option<Arc<Split>>,
}

impl QTensor {
    fn new(qtype: QType, rows: usize, cols: usize, data: Bytes) -> QTensor {
        QTensor { qtype, rows, cols, data, scales_offset: scales_offset(qtype, rows, cols), split: None }
    }

    /// A logical matrix whose rows live in two separate views of a GGUF file: a dense MLP's gate and up projections
    /// (rows `[0, first.rows)` from `first`, the following `second.rows` from `second`; `interleave` 0), or the gate and
    /// up experts of a MoE layer (`first` and `second` are `[experts * m, cols]`; logical row `e * 2m + k` is row
    /// `e * m + k` of `first` for `k < m`, else row `e * m + k - m` of `second`; `interleave` = m). It stands in for
    /// the stacked tensor the converter writes without copying either half.
    pub fn split(first: QTensor, second: QTensor, interleave: usize) -> Result<QTensor> {
        if first.qtype != second.qtype
            || first.cols != second.cols
            || first.split.is_some()
            || second.split.is_some()
            || !first.qtype.is_gguf()
            || first.rows != second.rows
        {
            return Err(Error::invalid(format!(
                "cannot stack {}x{} {} with {}x{} {}",
                first.rows, first.cols, first.qtype, second.rows, second.cols, second.qtype
            )));
        }
        if interleave > 0 && !first.rows.is_multiple_of(interleave) {
            return Err(Error::invalid(format!("invalid expert width {interleave} for {} rows", first.rows)));
        }
        let t = QTensor {
            qtype: first.qtype,
            rows: first.rows + second.rows,
            cols: first.cols,
            data: first.data.clone(),
            scales_offset: scales_offset(first.qtype, first.rows + second.rows, first.cols),
            split: None,
        };
        Ok(QTensor { split: Some(Arc::new(Split { first, second, interleave })), ..t })
    }

    pub fn qtype(&self) -> QType {
        self.qtype
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The bytes: blocks, scales and padding of the engine layout, or the plain blocks of a GGUF view. For a split
    /// tensor, the first view's.
    pub fn data(&self) -> &Bytes {
        &self.data
    }

    /// Byte offset of the scale region (see [`scales_offset`]).
    pub fn scales_offset(&self) -> usize {
        self.scales_offset
    }

    pub fn is_split(&self) -> bool {
        self.split.is_some()
    }

    /// The second view of a split tensor.
    pub fn second(&self) -> Option<&QTensor> {
        self.split.as_ref().map(|s| &s.second)
    }

    /// The first view of a split tensor.
    pub fn first(&self) -> Option<&QTensor> {
        self.split.as_ref().map(|s| &s.first)
    }

    /// The split layout: 0 = the rows of the second view follow those of the first, `m > 0` = per expert, `m` gate
    /// then `m` up rows. 0 for an unsplit tensor.
    pub fn interleave(&self) -> usize {
        self.split.as_ref().map_or(0, |s| s.interleave)
    }

    /// The view that holds logical row `r`: `self`, or for a split tensor the first view or the second.
    pub fn part_of(&self, r: usize) -> &QTensor {
        match &self.split {
            None => self,
            Some(s) => {
                if s.up_half(r, self.rows) {
                    &s.second
                } else {
                    &s.first
                }
            }
        }
    }

    /// Row of [`QTensor::part_of`]`(r)` that is logical row `r`.
    pub fn part_row(&self, r: usize) -> usize {
        match &self.split {
            None => r,
            Some(s) => {
                if s.interleave == 0 {
                    if s.up_half(r, self.rows) { r - self.rows / 2 } else { r }
                } else {
                    let m = s.interleave;
                    let e = r / (2 * m);
                    let k = r % (2 * m);
                    e * m + if k >= m { k - m } else { k }
                }
            }
        }
    }

    pub fn blocks_per_row(&self) -> usize {
        blocks_per_row(self.qtype, self.cols)
    }

    /// Byte offset of row `r`'s first quantized block.
    pub fn row_offset(&self, r: usize) -> usize {
        r * self.blocks_per_row() * self.qtype.block_bytes()
    }

    /// Byte offset of row `r`'s first scale.
    pub fn scale_offset(&self, r: usize) -> usize {
        self.scales_offset + r * self.blocks_per_row() * 4
    }

    /// The quantized blocks of row `r` (of this tensor, not of a split part).
    pub fn row_bytes(&self, r: usize) -> &[u8] {
        let n = self.blocks_per_row() * self.qtype.block_bytes();
        let off = self.row_offset(r);
        &self.data[off..off + n]
    }

    /// The f32 scale of block `b` of row `r` (types with a separate scale region only).
    pub fn scale(&self, r: usize, b: usize) -> f32 {
        debug_assert!(self.qtype.scale_bytes() > 0);
        let o = self.scale_offset(r) + 4 * b;
        f32::from_le_bytes([self.data[o], self.data[o + 1], self.data[o + 2], self.data[o + 3]])
    }

    /// Total bytes of the data (both views for a split tensor).
    pub fn byte_size(&self) -> usize {
        match &self.split {
            None => self.data.len(),
            Some(s) => self.data.len() + s.second.data.len(),
        }
    }

    /// Wraps an existing buffer in the layout produced by [`QTensor::quantize`] (e.g. a memory-mapped quant cache).
    pub fn view(qtype: QType, rows: usize, cols: usize, data: Bytes) -> Result<QTensor> {
        if data.len() != byte_size(qtype, rows, cols) {
            return Err(Error::invalid(format!("segment size does not match {rows}x{cols} {qtype}")));
        }
        Ok(QTensor::new(qtype, rows, cols, data))
    }

    /// Wraps the bytes of a ggml tensor in place: `rows` rows of `cols / block_size` contiguous blocks of `qtype` (a
    /// GGUF type or Q2_K / Q6_K, whose block layout is llama.cpp's), exactly `rows * cols / block_size * block_bytes`
    /// bytes, with no padding. The bytes need not be page aligned.
    pub fn mapped(qtype: QType, rows: usize, cols: usize, data: Bytes) -> Result<QTensor> {
        if qtype.scale_bytes() != 0 || !cols.is_multiple_of(qtype.block_size()) {
            return Err(Error::invalid(format!("{qtype} cannot view a {rows}x{cols} ggml tensor")));
        }
        let expect = rows * (cols / qtype.block_size()) * qtype.block_bytes();
        if data.len() != expect {
            return Err(Error::invalid(format!(
                "segment of {} bytes does not match {rows}x{cols} {qtype} ({expect})",
                data.len()
            )));
        }
        Ok(QTensor::new(qtype, rows, cols, data))
    }

    /// True if this tensor is a view of a GGUF file's bytes (not the engine's page-padded layout).
    pub fn is_mapped(&self) -> bool {
        self.qtype.is_gguf()
    }

    /// The experts `experts` of a stacked expert tensor (`rows_per_expert` rows per expert), copied in that order into
    /// new page-aligned memory: rows `[i*rows_per_expert, (i+1)*rows_per_expert)` of the result are expert
    /// `experts[i]`. The layout is this tensor's (the engine's blocks then scales, or a GGUF view's contiguous blocks);
    /// a split GGUF gate | up tensor is packed view by view.
    pub fn gather_experts(&self, experts: &[usize], rows_per_expert: usize) -> Result<QTensor> {
        if let Some(s) = &self.split {
            if s.interleave == 0 || rows_per_expert != 2 * s.interleave {
                return Err(Error::invalid(format!("not a split expert tensor of {rows_per_expert} rows per expert")));
            }
            return QTensor::split(
                s.first.gather_experts(experts, s.interleave)?,
                s.second.gather_experts(experts, s.interleave)?,
                s.interleave,
            );
        }
        let rows = experts.len() * rows_per_expert;
        let row_bytes = self.blocks_per_row() * self.qtype.block_bytes();
        let block_run = rows_per_expert * row_bytes;
        for &e in experts {
            if (e + 1) * rows_per_expert > self.rows {
                return Err(Error::invalid(format!("expert {e} is outside a tensor of {} rows", self.rows)));
            }
        }
        if self.qtype.is_gguf() {
            let size = rows * row_bytes;
            let mut buf = AlignedBuf::zeroed(size, PAGE);
            for (i, &e) in experts.iter().enumerate() {
                let src = self.row_offset(e * rows_per_expert);
                buf.as_mut_slice()[i * block_run..(i + 1) * block_run].copy_from_slice(&self.data[src..src + block_run]);
            }
            return QTensor::mapped(self.qtype, rows, self.cols, buf.into_bytes());
        }
        let mut b = QTensorBuilder::new(self.qtype, rows, self.cols);
        let scale_run = rows_per_expert * self.blocks_per_row() * self.qtype.scale_bytes();
        for (i, &e) in experts.iter().enumerate() {
            let r = e * rows_per_expert;
            let dst = b.row_offset(i * rows_per_expert);
            b.data_mut()[dst..dst + block_run].copy_from_slice(&self.data[self.row_offset(r)..self.row_offset(r) + block_run]);
            if scale_run > 0 {
                let dst = b.scale_offset(i * rows_per_expert);
                let src = self.scale_offset(r);
                b.data_mut()[dst..dst + scale_run].copy_from_slice(&self.data[src..src + scale_run]);
            }
        }
        Ok(b.finish())
    }

    /// Dequantizes row `r` into `dst[..cols]`.
    pub fn dequantize_row(&self, r: usize, dst: &mut [f32]) {
        if self.split.is_some() {
            self.part_of(r).dequantize_row(self.part_row(r), dst);
            return;
        }
        assert!(r < self.rows, "row {r} of {}", self.rows);
        assert!(dst.len() >= self.cols, "dst of {} floats for a row of {}", dst.len(), self.cols);
        let cols = self.cols;
        let row = self.row_bytes(r);
        match self.qtype {
            QType::Q2_K => q2k::dequantize_row(row, cols, dst),
            QType::Q6_K => q6k::dequantize_row(row, cols, dst),
            QType::Q4_0G => ggml::dequant_q4_0(row, cols, dst),
            QType::Q8_0G => ggml::dequant_q8_0(row, cols, dst),
            QType::Q4_K => ggml::dequant_q4_k(row, cols, dst),
            QType::Q5_K => ggml::dequant_q5_k(row, cols, dst),
            QType::Q4_1 => ggml::dequant_q4_1(row, cols, dst),
            QType::Q5_0 => ggml::dequant_q5_0(row, cols, dst),
            QType::Q5_1 => ggml::dequant_q5_1(row, cols, dst),
            QType::Q3_K => ggml::dequant_q3_k(row, cols, dst),
            QType::IQ4_NL => ggml::dequant_iq4_nl(row, cols, dst),
            QType::IQ4_XS => ggml::dequant_iq4_xs(row, cols, dst),
            QType::MXFP4 => ggml::dequant_mxfp4(row, cols, dst),
            QType::F16 => ggml::dequant_f16(row, cols, dst),
            QType::BF16 => ggml::dequant_bf16(row, cols, dst),
            QType::Q4_0 => {
                for (b, (blk, out)) in row.chunks_exact(16).zip(dst[..cols].chunks_exact_mut(QType::BLOCK)).enumerate() {
                    let d = self.scale(r, b);
                    for j in 0..16 {
                        let v = blk[j] as i32;
                        out[j] = ((v & 0xF) - 8) as f32 * d;
                        out[j + 16] = ((v >> 4) - 8) as f32 * d;
                    }
                }
            }
            QType::Q8_0 => {
                for (b, (blk, out)) in row.chunks_exact(32).zip(dst[..cols].chunks_exact_mut(QType::BLOCK)).enumerate() {
                    let d = self.scale(r, b);
                    for j in 0..QType::BLOCK {
                        out[j] = (blk[j] as i8) as f32 * d;
                    }
                }
            }
        }
    }

    /// Quantizes `rows x cols` weights supplied row by row. `src(r, dst)` fills `dst` (`cols` floats) with row `r`; it
    /// is called from several threads, each row once. Only the formats the engine produces (Q4_0, Q8_0, Q2_K, Q6_K).
    pub fn quantize(qtype: QType, rows: usize, cols: usize, src: &(dyn Fn(usize, &mut [f32]) + Sync)) -> Result<QTensor> {
        if qtype.is_gguf() {
            return Err(Error::invalid(format!("{qtype} is a view of GGUF data; the engine does not quantize to it")));
        }
        if !cols.is_multiple_of(QType::BLOCK) {
            return Err(Error::invalid(format!("cols {cols} is not a multiple of {}", QType::BLOCK)));
        }
        let mut buf = AlignedBuf::zeroed(byte_size(qtype, rows, cols), PAGE);
        let nb = blocks_per_row(qtype, cols);
        let row_bytes = nb * qtype.block_bytes();
        let so = scales_offset(qtype, rows, cols);
        let sb = qtype.scale_bytes();
        {
            let (blocks, rest) = buf.as_mut_slice().split_at_mut(so);
            let scales = &mut rest[..rows * nb * sb];
            let workers = std::thread::available_parallelism().map_or(1, |n| n.get()).min(rows.max(1));
            let per = rows.div_ceil(workers.max(1)).max(1);
            std::thread::scope(|scope| {
                let mut blocks = blocks;
                let mut scales = scales;
                let mut first = 0;
                while first < rows {
                    let n = per.min(rows - first);
                    let (b_chunk, b_rest) = blocks.split_at_mut(n * row_bytes);
                    let (s_chunk, s_rest) = scales.split_at_mut(n * nb * sb);
                    blocks = b_rest;
                    scales = s_rest;
                    scope.spawn(move || quantize_rows(qtype, cols, first, n, src, b_chunk, s_chunk));
                    first += n;
                }
            });
        }
        Ok(QTensor::new(qtype, rows, cols, buf.into_bytes()))
    }
}

impl Split {
    fn up_half(&self, r: usize, rows: usize) -> bool {
        if self.interleave == 0 { r >= rows / 2 } else { r % (2 * self.interleave) >= self.interleave }
    }
}

/// Quantizes rows `[first, first + n)` into the chunk of the block region and the chunk of the scale region.
fn quantize_rows(
    qtype: QType,
    cols: usize,
    first: usize,
    n: usize,
    src: &(dyn Fn(usize, &mut [f32]) + Sync),
    blocks: &mut [u8],
    scales: &mut [u8],
) {
    let nb = blocks_per_row(qtype, cols);
    let row_bytes = nb * qtype.block_bytes();
    let mut row = vec![0f32; cols];
    for i in 0..n {
        src(first + i, &mut row);
        let q = &mut blocks[i * row_bytes..(i + 1) * row_bytes];
        match qtype {
            QType::Q2_K => {
                for b in 0..nb {
                    let off = b * q2k::BLOCK;
                    q2k::quantize_block(&row[off..], q2k::BLOCK.min(cols - off), &mut q[b * q2k::BLOCK_BYTES..]);
                }
            }
            QType::Q6_K => {
                for b in 0..nb {
                    let off = b * q6k::BLOCK;
                    q6k::quantize_block(&row[off..], q6k::BLOCK.min(cols - off), &mut q[b * q6k::BLOCK_BYTES..]);
                }
            }
            QType::Q4_0 => {
                for b in 0..nb {
                    let d = quantize_block_q4(&row[b * 32..b * 32 + 32], &mut q[b * 16..b * 16 + 16]);
                    scales[(i * nb + b) * 4..(i * nb + b) * 4 + 4].copy_from_slice(&d.to_le_bytes());
                }
            }
            _ => {
                for b in 0..nb {
                    let d = quantize_block_q8(&row[b * 32..b * 32 + 32], &mut q[b * 32..b * 32 + 32]);
                    scales[(i * nb + b) * 4..(i * nb + b) * 4 + 4].copy_from_slice(&d.to_le_bytes());
                }
            }
        }
    }
}

/// Same scheme as llama.cpp Q4_0: the largest-magnitude value maps to -8. Writes 16 bytes into `q` and returns the
/// block scale (an f32 in the engine's layout).
pub fn quantize_block_q4(x: &[f32], q: &mut [u8]) -> f32 {
    let mut amax = 0f32;
    let mut max = 0f32;
    for &v in &x[..QType::BLOCK] {
        if v.abs() > amax {
            amax = v.abs();
            max = v;
        }
    }
    let d = max / -8f32;
    let id = if d != 0.0 { 1f32 / d } else { 0.0 };
    for j in 0..16 {
        // (int) of a float saturates and truncates toward zero, as Rust's `as`
        let lo = 15.min((x[j] * id + 8.5f32) as i32);
        let hi = 15.min((x[j + 16] * id + 8.5f32) as i32);
        q[j] = (lo | (hi << 4)) as u8;
    }
    d
}

/// Writes 32 signed bytes into `q` and returns the block scale.
///
/// Same scheme as llama.cpp Q8_0 except for the rounding of exact halves: `Math.round` rounds them up (`-2.5 -> -2`),
/// C's `roundf` away from zero (`-2.5 -> -3`). It only affects weights whose scaled value is exactly `k + 0.5` in
/// float, so quality is unchanged, but Q8_0 bytes are not guaranteed to match llama.cpp's; changing it would alter
/// every existing cache.
pub fn quantize_block_q8(x: &[f32], q: &mut [u8]) -> f32 {
    let mut amax = 0f32;
    for &v in &x[..QType::BLOCK] {
        amax = javamath::max(amax, v.abs());
    }
    let d = amax / 127f32;
    let id = if d != 0.0 { 1f32 / d } else { 0.0 };
    for j in 0..QType::BLOCK {
        q[j] = javamath::round(x[j] * id) as u8; // (byte): the low 8 bits
    }
    d
}

/// A zeroed tensor in the engine's page-aligned layout for the converter to fill: [`QTensor::quantize`] covers the
/// formats the engine produces; the block bytes are written directly (through [`QTensorBuilder::row_mut`]) for the
/// ggml formats it only copies (gpt-oss's MXFP4 experts).
pub struct QTensorBuilder {
    qtype: QType,
    rows: usize,
    cols: usize,
    buf: AlignedBuf,
}

impl QTensorBuilder {
    /// Panics if `cols` is not a multiple of the block size of a GGUF type (a caller bug, as in Java's
    /// `IllegalArgumentException`; use [`QTensorBuilder::try_new`] for a `Result`).
    pub fn new(qtype: QType, rows: usize, cols: usize) -> QTensorBuilder {
        QTensorBuilder::try_new(qtype, rows, cols).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn try_new(qtype: QType, rows: usize, cols: usize) -> Result<QTensorBuilder> {
        if !cols.is_multiple_of(qtype.block_size()) && qtype.is_gguf() {
            return Err(Error::invalid(format!("{qtype} needs a multiple of {} columns, got {cols}", qtype.block_size())));
        }
        Ok(QTensorBuilder { qtype, rows, cols, buf: AlignedBuf::zeroed(byte_size(qtype, rows, cols), PAGE) })
    }

    pub fn row_offset(&self, r: usize) -> usize {
        r * blocks_per_row(self.qtype, self.cols) * self.qtype.block_bytes()
    }

    pub fn scale_offset(&self, r: usize) -> usize {
        scales_offset(self.qtype, self.rows, self.cols) + r * blocks_per_row(self.qtype, self.cols) * 4
    }

    /// The whole buffer (blocks, scales, padding).
    pub fn data_mut(&mut self) -> &mut [u8] {
        self.buf.as_mut_slice()
    }

    /// The block bytes of row `r`.
    pub fn row_mut(&mut self, r: usize) -> &mut [u8] {
        let n = blocks_per_row(self.qtype, self.cols) * self.qtype.block_bytes();
        let off = self.row_offset(r);
        &mut self.buf.as_mut_slice()[off..off + n]
    }

    /// Copies all rows of `src` (same type and width) into rows `[dst_row, dst_row + src.rows)`.
    pub fn set_rows(&mut self, dst_row: usize, src: &QTensor) -> Result<()> {
        if src.qtype != self.qtype || src.cols != self.cols || dst_row + src.rows > self.rows || src.split.is_some() {
            return Err(Error::invalid(format!(
                "cannot copy {}x{} {} into rows {dst_row}.. of {}x{} {}",
                src.rows, src.cols, src.qtype, self.rows, self.cols, self.qtype
            )));
        }
        let nb = blocks_per_row(self.qtype, self.cols);
        let n = src.rows * nb * self.qtype.block_bytes();
        let (d, s) = (self.row_offset(dst_row), src.row_offset(0));
        self.buf.as_mut_slice()[d..d + n].copy_from_slice(&src.data[s..s + n]);
        if self.qtype.scale_bytes() > 0 {
            let n = src.rows * nb * self.qtype.scale_bytes();
            let (d, s) = (self.scale_offset(dst_row), src.scale_offset(0));
            self.buf.as_mut_slice()[d..d + n].copy_from_slice(&src.data[s..s + n]);
        }
        Ok(())
    }

    pub fn finish(self) -> QTensor {
        QTensor::new(self.qtype, self.rows, self.cols, self.buf.into_bytes())
    }
}
