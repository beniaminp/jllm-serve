//! Port of cpu/CpuMatmul.java: the quantized matmul of the CPU backends, `out[t, r] (+)= dot(W[r, :], in[t, :])` for
//! `t < n`, parallel over output rows (single token) or four-row groups (several tokens), see docs/07 §7.4.
//!
//! * `n == 1`: with int8 activations on and a type [`int8::supports`], the activation is quantized once and each thread's
//!   range of rows is one [`int8::dot_rows`] call; otherwise every row is a float dot ([`gguf_float::dot_row`]).
//! * `1 < n <= few_rows` (a decode step batched across slots, a speculative verification run, a short prefill) with an int8
//!   kernel for the tensor: every token is quantized once and run through the single-token kernel, chunk of weight rows by
//!   chunk (`CHUNK_BYTES`), so a chunk read from memory serves all the tokens from the cache; each token's result is the
//!   single-token result bit for bit (docs/07 §7.4.1).
//! * `n > 1` otherwise: four rows are dequantized into thread-local scratch once and reused for every token ([`vector::dot4x4`]
//!   / [`vector::dot4`]); rows left over when `rows % 4 != 0` fall back to the row dot. In **deterministic** mode
//!   (`CpuBackend.DETERMINISTIC`) the tokens go one by one through the single-token path instead (docs/07 §7.14), so a
//!   token's result never depends on how many tokens share the call.
//!
//! The Java `permute` path of the K-quants (a Vector API workaround for byte widening) and the JIT probes
//! (`int8Faster`, `batchRows`) are not ported: the int8 kernels are native here, so `int8 = auto` is simply on, and
//! `few_rows` is a plain setting (default 3, the measured default of Java's probe).

use crate::act::Activation;
use crate::gguf_float;
use crate::int8;
use crate::level::Level;
use crate::pool::ThreadPool;
use crate::vector;
use jllm_formats::QTensor;
use std::cell::RefCell;
use std::sync::Arc;

/// Weight bytes of the row chunk a few-rows pass reuses from the cache for all its tokens: within a core's L2 (measured
/// in Java on Qwen3-0.6B, docs/07 §7.4.1: 8 KB and 32 KB slower, 512 KB no better).
pub const CHUNK_BYTES: usize = 128 * 1024;

/// `backend.cpu.batch-int8-rows` default (`BATCH_DEFAULT`).
pub const BATCH_DEFAULT: usize = 3;

/// A mutable output shared by the pool's tasks. Each task writes only the rows of its own range, so the writes are
/// disjoint; the owner does not touch the buffer until `for_range` has returned.
#[derive(Clone, Copy)]
struct Out {
    p: *mut f32,
    len: usize,
}
// SAFETY: see the type comment: tasks write disjoint index sets.
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

impl Out {
    fn new(s: &mut [f32]) -> Out {
        Out { p: s.as_mut_ptr(), len: s.len() }
    }
    /// # Safety
    /// The caller must be the only user of `[start, start + n)` while the slice lives.
    #[allow(clippy::mut_from_ref)]
    unsafe fn slice(&self, start: usize, n: usize) -> &mut [f32] {
        assert!(start + n <= self.len);
        // SAFETY: in bounds (asserted); exclusivity is the caller's contract
        unsafe { std::slice::from_raw_parts_mut(self.p.add(start), n) }
    }
}

thread_local! {
    /// The thread's float scratch: dequantized row groups (four rows) and the decoded row of a float dot.
    static SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

fn with_scratch<R>(len: usize, f: impl FnOnce(&mut Vec<f32>) -> R) -> R {
    SCRATCH.with(|s| {
        let mut s = s.borrow_mut();
        if s.len() < len {
            s.resize(len, 0.0);
        }
        f(&mut s)
    })
}

/// `backend.cpu.batch-int8-rows` process-wide (Java `CpuMatmul.fewRows`): new matmuls start from it.
static GLOBAL_FEW_ROWS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(3);

/// Applies `backend.cpu.batch-int8-rows` (0..=64) process-wide (Java `CpuMatmul.configureFewRows`).
pub fn configure_few_rows(rows: usize) {
    assert!(rows <= 64, "backend.cpu.batch-int8-rows must be 0..64, got {rows}");
    GLOBAL_FEW_ROWS.store(rows, std::sync::atomic::Ordering::Relaxed);
}

/// The current process-wide `backend.cpu.batch-int8-rows`.
pub fn global_few_rows() -> usize {
    GLOBAL_FEW_ROWS.load(std::sync::atomic::Ordering::Relaxed)
}

pub struct CpuMatmul {
    pool: Arc<ThreadPool>,
    int8: bool,
    deterministic: bool,
    few_rows: usize,
    level: Level,
    act: Activation,
    acts: Vec<Activation>,
}

impl CpuMatmul {
    /// `int8`: quantize single-token activations to int8 and use the integer kernels where the type has one.
    pub fn new(pool: Arc<ThreadPool>, int8: bool, deterministic: bool) -> CpuMatmul {
        CpuMatmul::with_level(pool, int8, deterministic, Level::active())
    }

    /// Like [`CpuMatmul::new`] with an explicit kernel level (tests, benchmarks).
    pub fn with_level(pool: Arc<ThreadPool>, int8: bool, deterministic: bool, level: Level) -> CpuMatmul {
        CpuMatmul {
            pool,
            int8,
            deterministic,
            few_rows: global_few_rows(),
            level,
            act: Activation::new(),
            acts: Vec::new(),
        }
    }

    /// `backend.cpu.batch-int8-rows` (0..=64): passes of up to this many tokens run every token through the int8 kernel;
    /// 0 = the float tiles for every `n > 1`.
    pub fn set_few_rows(&mut self, rows: usize) {
        assert!(rows <= 64, "backend.cpu.batch-int8-rows must be 0..64, got {rows}");
        self.few_rows = rows;
    }

    pub fn few_rows(&self) -> usize {
        self.few_rows
    }

    pub fn pool(&self) -> &Arc<ThreadPool> {
        &self.pool
    }

    /// Whether the single-token matmul of `wt` runs in the int8 kernels.
    pub fn use_int8(&self, wt: &QTensor) -> bool {
        self.int8 && int8::supports(wt)
    }

    /// Whether int8 activations are enabled (`backend.cpu.int8-activations`).
    pub fn int8(&self) -> bool {
        self.int8
    }

    /// Dots of rows `[r0, r1)` of `wt` against one activation row, with the single-token kernel of the weight type
    /// (int8 when `use_int8`, else the float row dot). Used by the MoE experts for a subset of an expert's rows.
    pub fn dot_range(&mut self, wt: &QTensor, r0: usize, r1: usize, inp: &[f32], out: &mut [f32], acc: bool) {
        let cols = wt.cols();
        assert!(r1 <= wt.rows() && out.len() >= r1 - r0 && inp.len() >= cols);
        if self.use_int8(wt) {
            self.act.quantize_at(self.level, &inp[..cols]);
            int8::dot_rows(self.level, wt, r0, r1, &self.act, 0, out, acc);
            return;
        }
        with_scratch(cols, |tmp| {
            for r in r0..r1 {
                let v = gguf_float::dot_row(wt, r, &inp[..cols], tmp);
                let o = &mut out[r - r0];
                *o = if acc { *o + v } else { v };
            }
        });
    }

    /// Like [`CpuMatmul::dot_range`] but always the float row dot (the MoE prefill path of Java's `expertMatmul`, which
    /// dequantizes weight rows to floats regardless of the int8 activation setting).
    pub fn dot_range_float(&mut self, wt: &QTensor, r0: usize, r1: usize, inp: &[f32], out: &mut [f32], acc: bool) {
        let cols = wt.cols();
        assert!(r1 <= wt.rows() && out.len() >= r1 - r0 && inp.len() >= cols);
        with_scratch(cols, |tmp| {
            for r in r0..r1 {
                let v = gguf_float::dot_row(wt, r, &inp[..cols], tmp);
                let o = &mut out[r - r0];
                *o = if acc { *o + v } else { v };
            }
        });
    }

    /// What computes the int8 dot products, for the backends' names.
    pub fn describe_int8(&self) -> String {
        format!("int8 activations ({})", self.level)
    }

    /// `out[t * wt.rows + r] (+)= dot(W[r, :], inp[t * cols ..])` over all rows of `wt`.
    pub fn mul(&mut self, wt: &QTensor, inp: &[f32], out: &mut [f32], n: usize, acc: bool) {
        self.mul_rows(wt, wt.rows(), inp, out, n, acc);
    }

    /// [`CpuMatmul::mul`] over the first `rows` rows of `wt`; for `n > 1` the output row stride stays `wt.rows()`.
    pub fn mul_rows(&mut self, wt: &QTensor, rows: usize, inp: &[f32], out: &mut [f32], n: usize, acc: bool) {
        let cols = wt.cols();
        let stride = wt.rows();
        assert!(rows <= stride && inp.len() >= n * cols && n >= 1);
        assert!(out.len() >= (n - 1) * stride + rows, "output of {} floats for {n} x {rows}", out.len());
        if n == 1 {
            self.mul_one(wt, rows, inp, out, acc);
            return;
        }
        if self.deterministic {
            for t in 0..n {
                self.mul_one(wt, rows, &inp[t * cols..(t + 1) * cols], &mut out[t * stride..], acc);
            }
            return;
        }
        if n <= self.few_rows && self.use_int8(wt) {
            self.mul_few(wt, rows, inp, out, n, acc);
            return;
        }
        self.mul_tiles(wt, rows, inp, out, n, acc);
    }

    /// The single-token kernel: `out[r] (+)= dot(W[r, :], inp)` for `r < rows`, parallel over rows.
    fn mul_one(&mut self, wt: &QTensor, rows: usize, inp: &[f32], out: &mut [f32], acc: bool) {
        let cols = wt.cols();
        let o = Out::new(out);
        if self.use_int8(wt) {
            self.act.quantize_at(self.level, &inp[..cols]);
            let (act, level) = (&self.act, self.level);
            self.pool.for_range(rows, 16, |r0, r1| {
                // SAFETY: rows r0..r1 belong to this task only
                let dst = unsafe { o.slice(r0, r1 - r0) };
                int8::dot_rows(level, wt, r0, r1, act, 0, dst, acc);
            });
            return;
        }
        let x = &inp[..cols];
        self.pool.for_range(rows, 16, |r0, r1| {
            with_scratch(cols, |tmp| {
                // SAFETY: as above
                let dst = unsafe { o.slice(r0, r1 - r0) };
                for r in r0..r1 {
                    let v = gguf_float::dot_row(wt, r, x, tmp);
                    dst[r - r0] = if acc { dst[r - r0] + v } else { v };
                }
            });
        });
    }

    /// A few tokens with the int8 kernel: each token quantized once, then per thread, chunk of `CHUNK_BYTES` weight rows by
    /// chunk, the single-token kernel for every token.
    fn mul_few(&mut self, wt: &QTensor, rows: usize, inp: &[f32], out: &mut [f32], n: usize, acc: bool) {
        let cols = wt.cols();
        let stride = wt.rows();
        while self.acts.len() < n {
            self.acts.push(Activation::new());
        }
        for t in 0..n {
            self.acts[t].quantize_at(self.level, &inp[t * cols..(t + 1) * cols]);
        }
        let row_bytes = wt.blocks_per_row() * (wt.qtype().block_bytes() + wt.qtype().scale_bytes());
        let chunk = (CHUNK_BYTES / row_bytes.max(1)).max(16);
        let (acts, level) = (&self.acts[..n], self.level);
        let o = Out::new(out);
        self.pool.for_range(rows, 16, |r0, r1| {
            let mut c0 = r0;
            while c0 < r1 {
                let c1 = r1.min(c0 + chunk);
                for (t, a) in acts.iter().enumerate() {
                    // SAFETY: rows c0..c1 of token t belong to this task only
                    let dst = unsafe { o.slice(t * stride + c0, c1 - c0) };
                    int8::dot_rows(level, wt, c0, c1, a, 0, dst, acc);
                }
                c0 = c1;
            }
        });
    }

    /// Prefill: four rows dequantized into the thread's scratch once and reused for every token.
    fn mul_tiles(&mut self, wt: &QTensor, rows: usize, inp: &[f32], out: &mut [f32], n: usize, acc: bool) {
        let cols = wt.cols();
        let stride = wt.rows();
        assert!(cols.is_multiple_of(8), "tiles need columns that are a multiple of 8, got {cols}");
        let groups = rows.div_ceil(4);
        let o = Out::new(out);
        self.pool.for_range(groups, 1, |g0, g1| {
            with_scratch(4 * cols, |tmp| {
                for g in g0..g1 {
                    let r = g * 4;
                    if r + 4 <= rows {
                        for k in 0..4 {
                            gguf_float::dequant_row(wt, r + k, &mut tmp[k * cols..(k + 1) * cols]);
                        }
                        let w = &tmp[..4 * cols];
                        let mut t = 0;
                        while t + 4 <= n {
                            let xs = [0, 1, 2, 3].map(|v| &inp[(t + v) * cols..(t + v + 1) * cols]);
                            let mut tile = [[0f32; 4]; 4];
                            if acc {
                                for v in 0..4 {
                                    // SAFETY: rows r..r+4 of token t + v belong to this task only
                                    tile[v].copy_from_slice(unsafe { o.slice((t + v) * stride + r, 4) });
                                }
                            }
                            vector::dot4x4(w, cols, xs, &mut tile, acc);
                            for v in 0..4 {
                                // SAFETY: as above
                                unsafe { o.slice((t + v) * stride + r, 4) }.copy_from_slice(&tile[v]);
                            }
                            t += 4;
                        }
                        while t < n {
                            // SAFETY: as above
                            let dst = unsafe { o.slice(t * stride + r, 4) };
                            let mut four = [0f32; 4];
                            four.copy_from_slice(dst);
                            vector::dot4(w, cols, &inp[t * cols..(t + 1) * cols], &mut four, acc);
                            dst.copy_from_slice(&four);
                            t += 1;
                        }
                    } else {
                        let mut row = vec![];
                        for rr in r..rows {
                            for t in 0..n {
                                let v = gguf_float::dot_row(wt, rr, &inp[t * cols..(t + 1) * cols], &mut row);
                                // SAFETY: row rr of token t belongs to this task only
                                let d = unsafe { o.slice(t * stride + rr, 1) };
                                d[0] = if acc { d[0] + v } else { v };
                            }
                        }
                    }
                }
            });
        });
    }
}
