//! The inner loops of `KvCache.java`: `score4/2/1`, `accumulate4/1`, `addRow`, the f16 widening of `F16.lowHalf` /
//! `highHalf`, the per-thread scratch and the shared output view the pool tasks write through.
//!
//! **Why the layout of the loops does not change the bits.** Every score is one chain of FMAs over the head elements
//! (`acc = fma(k[i], q[i], acc)`, `i` ascending, starting from 0, then `* scale`) and every output element is one chain of
//! FMAs over the keys (`out = fma(v[s], p[s], out)`, `s` ascending, continuing from what is in memory). The Java code
//! computes 16 keys (two vectors) at a time; here a `[f32; 16]` accumulator does the same per lane, and `mul_add` is the
//! fused operation of `Math.fma` whether the CPU has FMA (the tile tasks run in an AVX2 + FMA compiled copy, see
//! `attention.rs`) or not (a software fma, slow, same bits). So prefill, decode and every kernel variant agree bit for bit.

use std::cell::RefCell;

use super::CHUNK;

/// A mutable `f32` array that several pool tasks write at *disjoint* places: the attention output (each (query row, head)
/// owns `head_dim` floats) and the decode score matrix (each task owns its rows or its key range).
#[derive(Clone, Copy)]
pub struct SharedOut {
    ptr: *mut f32,
    len: usize,
}

// SAFETY: a plain pointer to floats; the users (the tile and decode tasks) partition the array between tasks, and the
// pool joins every task before the array is used again.
unsafe impl Send for SharedOut {}
// SAFETY: see above.
unsafe impl Sync for SharedOut {}

impl SharedOut {
    pub fn new(s: &mut [f32]) -> SharedOut {
        SharedOut { ptr: s.as_mut_ptr(), len: s.len() }
    }

    /// `[o, o + n)` as a mutable slice.
    ///
    /// # Safety
    /// No other task reads or writes these floats while the slice lives.
    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice_mut(&self, o: usize, n: usize) -> &mut [f32] {
        assert!(o + n <= self.len);
        // SAFETY: in range (asserted); exclusive by the caller's contract.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(o), n) }
    }

    /// `[o, o + n)` as a shared slice.
    ///
    /// # Safety
    /// No task writes these floats while the slice lives.
    #[inline(always)]
    pub unsafe fn slice(&self, o: usize, n: usize) -> &[f32] {
        assert!(o + n <= self.len);
        // SAFETY: in range (asserted); nobody writes by the caller's contract.
        unsafe { std::slice::from_raw_parts(self.ptr.add(o), n) }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

thread_local! {
    /// Per thread, grown on demand (Java `KvCache.scratch`): scores of a tile, one block of K chunks or V rows, exact rows.
    static SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// This thread's scratch, at least `len` floats (contents unspecified); handed back to the thread on drop. A guard instead of
/// a closure so that the kernels that use it stay one function the AVX2 + FMA copies can inline everything into.
pub struct Scratch(Vec<f32>);

impl Scratch {
    pub fn take(len: usize) -> Scratch {
        let mut v = SCRATCH.with(|s| std::mem::take(&mut *s.borrow_mut()));
        if v.len() < len {
            v = vec![0f32; len];
        }
        Scratch(v)
    }
}

impl std::ops::Deref for Scratch {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        &self.0
    }
}

impl std::ops::DerefMut for Scratch {
    fn deref_mut(&mut self) -> &mut [f32] {
        &mut self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let v = std::mem::take(&mut self.0);
        // a nested take (not done by the kernels) would have put its own back first; keep the larger
        SCRATCH.with(|s| {
            let mut s = s.borrow_mut();
            if s.len() < v.len() {
                *s = v;
            }
        });
    }
}

/// Scores of `R` query rows against the [`CHUNK`] keys of the transposed chunk `k` (`[hd][CHUNK]`): 16 keys at a time, one
/// FMA per head element and row, then `* scale`. Returns row `r`'s [`CHUNK`] scores (Java `score4` / `score2` / `score1`,
/// which differ only in how many rows share the key loads, and wrote the scores straight into the score matrix).
#[inline(always)]
pub fn score_chunk<const R: usize>(k: &[f32], hd: usize, q: &[f32], qo: [usize; R], scale: f32) -> [[f32; CHUNK]; R] {
    let mut out = [[0f32; CHUNK]; R];
    for v in (0..CHUNK).step_by(16) {
        let mut acc = [[0f32; 16]; R];
        for i in 0..hd {
            let kk: &[f32; 16] = k[i * CHUNK + v..i * CHUNK + v + 16].try_into().unwrap();
            for r in 0..R {
                let x = q[qo[r] + i];
                for l in 0..16 {
                    acc[r][l] = kk[l].mul_add(x, acc[r][l]);
                }
            }
        }
        for r in 0..R {
            for l in 0..16 {
                out[r][v + l] = acc[r][l] * scale;
            }
        }
    }
    out
}

/// Keys `[from, to)` (inside the block that starts at key `b0`) of the `R` rows `rows` added to their outputs: `p[r]` is
/// the offset of row `r`'s probabilities in `sc`, `qo[r]` the offset of its output in `att`. Up to 16 output elements per
/// row in registers; every element still adds the keys in ascending order (Java `accumulate4` / `accumulate1`).
#[inline(always)]
pub fn accumulate<const R: usize>(
    sc: &[f32],
    p: [usize; R],
    from: usize,
    to: usize,
    b0: usize,
    v: &[f32],
    v_base: usize,
    v_stride: usize,
    att: &SharedOut,
    qo: [usize; R],
    hd: usize,
) {
    if from >= to {
        return;
    }
    let mut c = 0;
    // one row alone gets four vectors in flight (the FMA latency is 4 cycles), several rows share each V load
    while R == 1 && c + 32 <= hd {
        acc_cols::<R, 32>(sc, p, from, to, b0, v, v_base, v_stride, att, qo, c);
        c += 32;
    }
    while c + 16 <= hd {
        acc_cols::<R, 16>(sc, p, from, to, b0, v, v_base, v_stride, att, qo, c);
        c += 16;
    }
    while c < hd {
        acc_cols::<R, 8>(sc, p, from, to, b0, v, v_base, v_stride, att, qo, c);
        c += 8;
    }
}

#[inline(always)]
fn acc_cols<const R: usize, const W: usize>(
    sc: &[f32],
    p: [usize; R],
    from: usize,
    to: usize,
    b0: usize,
    v: &[f32],
    v_base: usize,
    v_stride: usize,
    att: &SharedOut,
    qo: [usize; R],
    c: usize,
) {
    let mut x = [[0f32; W]; R];
    for r in 0..R {
        // SAFETY: this row's output belongs to the calling task alone (rows of a tile are disjoint); see `SharedOut`.
        x[r].copy_from_slice(unsafe { att.slice(qo[r] + c, W) });
    }
    for s in from..to {
        let vo = v_base + (s - b0) * v_stride + c;
        let vv: &[f32; W] = v[vo..vo + W].try_into().unwrap();
        for r in 0..R {
            let w = sc[p[r] + s];
            for l in 0..W {
                x[r][l] = vv[l].mul_add(w, x[r][l]);
            }
        }
    }
    for r in 0..R {
        // SAFETY: as above.
        unsafe { att.slice_mut(qo[r] + c, W) }.copy_from_slice(&x[r]);
    }
}

/// `y[yo ..] += p * v[vo ..]` over `n` elements, one fused multiply-add per element (Java `addRow`).
#[inline(always)]
pub fn add_row(p: f32, v: &[f32], y: &mut [f32]) {
    for (y, v) in y.iter_mut().zip(v) {
        *y = v.mul_add(p, *y);
    }
}

// ------------------------------------------------------------------------------------------------ halves

const EXP_MASK: u32 = 0x0F80_0000; // a half's exponent after the shift to f32 position
const SIGN: u32 = 0x8000_0000;
const REBIAS: u32 = 112 << 23; // f32 bias 127 - f16 bias 15
const SUB_MAGIC: f32 = 6.103_515_6e-5; // 2^-14: subnormals are renormalized by a float subtraction

/// The half `h` as a float with the arithmetic of `KvCache.F16.lowHalf` (a shift, a mask, an integer add for the exponent;
/// subnormals through one exact float subtraction): exact for zeros, subnormals and normals; an infinity or NaN, which a KV
/// cache does not hold, comes out as a large finite value (65536), like in Java. Branch-free so that loops over it
/// vectorize.
#[inline(always)]
pub fn half_fast(h: u16) -> f32 {
    let x = h as u32;
    let em = (x << 13) & 0x0FFF_E000;
    let normal = em.wrapping_add(REBIAS);
    let sub = (f32::from_bits(em.wrapping_add(REBIAS + (1 << 23))) - SUB_MAGIC).to_bits();
    let m = ((em & EXP_MASK == 0) as u32).wrapping_neg(); // all ones for a subnormal / zero: a mask select vectorizes
    let bits = (sub & m) | (normal & !m);
    f32::from_bits(bits | ((x << 16) & SIGN))
}

#[inline(always)]
#[allow(dead_code)] // the scalar reference; on AArch64 the NEON kernel is used
fn widen_halves_imp(src: &[u16], dst: &mut [f32]) {
    for (d, &h) in dst.iter_mut().zip(src) {
        *d = half_fast(h);
    }
}

/// [`half_fast`] on 8 halves at a time with AVX2 intrinsics: the same shifts, mask, integer add and one float subtraction.
/// (LLVM left the portable loop scalar: it turns the select between the two paths into a `cmov` per element.)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn widen_halves_avx2(src: &[u16], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = src.len().min(dst.len());
    let mut i = 0;
    // SAFETY (whole block): AVX2 is enabled for this function; every load reads 8 u16 at `src[i..i + 8]` and every store
    // writes 8 f32 at `dst[i..i + 8]`, with `i + 8 <= n <= src.len(), dst.len()` (unaligned accesses).
    unsafe {
        let exp_mask = _mm256_set1_epi32(EXP_MASK as i32);
        let em_mask = _mm256_set1_epi32(0x0FFF_E000);
        let rebias = _mm256_set1_epi32(REBIAS as i32);
        let one_exp = _mm256_set1_epi32(1 << 23);
        let sign = _mm256_set1_epi32(SIGN as i32);
        let magic = _mm256_set1_ps(SUB_MAGIC);
        let zero = _mm256_setzero_si256();
        while i + 8 <= n {
            let x = _mm256_cvtepu16_epi32(_mm_loadu_si128(src.as_ptr().add(i) as *const __m128i));
            let em = _mm256_and_si256(_mm256_slli_epi32(x, 13), em_mask);
            let normal = _mm256_add_epi32(em, rebias);
            let sub = _mm256_castps_si256(_mm256_sub_ps(_mm256_castsi256_ps(_mm256_add_epi32(normal, one_exp)), magic));
            let is_sub = _mm256_cmpeq_epi32(_mm256_and_si256(em, exp_mask), zero);
            let bits = _mm256_blendv_epi8(normal, sub, is_sub);
            let out = _mm256_or_si256(bits, _mm256_and_si256(_mm256_slli_epi32(x, 16), sign));
            _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, out);
            i += 8;
        }
    }
    for j in i..n {
        dst[j] = half_fast(src[j]);
    }
}

/// NEON form of [`half_fast`] on 8 halves at a time (two 4-lane vectors): the same shifts, masks, integer add and
/// one exact float subtraction / select, so the bits are identical to [`half_fast`] for every input, including the
/// Java-style "large finite" value for inf / NaN.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn widen_halves_neon(src: &[u16], dst: &mut [f32]) {
    use std::arch::aarch64::*;
    let n = src.len().min(dst.len());
    let mut i = 0;
    // SAFETY: baseline NEON is always present on AArch64; every load reads 4 (or 8) u16 at `src[i..]`, every store
    // writes the same count of f32 at `dst[i..]`, with `i + count <= n <= src.len(), dst.len()`.
    unsafe {
        let exp_mask = vdupq_n_u32(EXP_MASK);
        let em_mask = vdupq_n_u32(0x0FFF_E000);
        let rebias = vdupq_n_u32(REBIAS);
        let rebias_sub = vdupq_n_u32(REBIAS + (1 << 23));
        let sign = vdupq_n_u32(SIGN);
        let magic = vdupq_n_f32(SUB_MAGIC);
        let zero = vdupq_n_u32(0);
        let store = |x: uint32x4_t, p: *mut f32| {
            let em = vandq_u32(vshlq_n_u32(x, 13), em_mask);
            let normal = vaddq_u32(em, rebias);
            let sub = vsubq_f32(vreinterpretq_f32_u32(vaddq_u32(em, rebias_sub)), magic);
            let is_sub = vceqq_u32(vandq_u32(em, exp_mask), zero);
            let bits = vbslq_u32(is_sub, vreinterpretq_u32_f32(sub), normal);
            let out = vorrq_u32(bits, vandq_u32(vshlq_n_u32(x, 16), sign));
            vst1q_f32(p, vreinterpretq_f32_u32(out));
        };
        while i + 8 <= n {
            let h0 = vld1_u16(src.as_ptr().add(i));
            let h1 = vld1_u16(src.as_ptr().add(i + 4));
            store(vmovl_u16(h0), dst.as_mut_ptr().add(i));
            store(vmovl_u16(h1), dst.as_mut_ptr().add(i + 4));
            i += 8;
        }
        while i + 4 <= n {
            store(vmovl_u16(vld1_u16(src.as_ptr().add(i))), dst.as_mut_ptr().add(i));
            i += 4;
        }
    }
    for j in i..n {
        dst[j] = half_fast(src[j]);
    }
}

/// `dst[i] = half_fast(src[i])`. The cache layouts call this through `dyn KvRows`, so it is not inlined into the AVX2 copy of
/// the tile tasks and needs its own run-time dispatch (the baseline loop is scalar and made f16 decode twice as slow as f32).
/// Integer shifts and one exact float subtraction: the bits do not depend on the copy.
pub fn widen_halves(src: &[u16], dst: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected on this CPU.
        return unsafe { widen_halves_avx2(src, dst) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on AArch64 and the kernel checks the slice lengths.
        unsafe { widen_halves_neon(src, dst) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    widen_halves_imp(src, dst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jllm_formats::halves::f16_to_f32;

    #[test]
    fn half_fast_is_exact_for_every_finite_half() {
        for h in 0..=u16::MAX {
            if (h >> 10) & 0x1f == 0x1f {
                continue; // infinity / NaN: not held by a cache
            }
            assert_eq!(half_fast(h).to_bits(), f16_to_f32(h).to_bits(), "{h:#06x}");
        }
        assert_eq!(half_fast(0x7c00), 65536.0); // Java's "large finite" for an infinity
    }

    #[test]
    fn widen_halves_matches_half_fast_for_every_half_and_any_length() {
        let all: Vec<u16> = (0..=u16::MAX).collect();
        for len in [0usize, 1, 7, 8, 9, 65535, 65536] {
            let mut d = vec![0f32; len];
            widen_halves(&all[..len], &mut d);
            for (i, &x) in d.iter().enumerate() {
                assert_eq!(x.to_bits(), half_fast(all[i]).to_bits(), "{i:#06x} len {len}");
            }
        }
    }

    #[test]
    fn score_chunk_rows_agree_across_widths() {
        let hd = 24;
        let k: Vec<f32> = (0..hd * CHUNK).map(|i| ((i * 37 % 101) as f32 - 50.0) / 13.0).collect();
        let q: Vec<f32> = (0..4 * hd).map(|i| ((i * 29 % 61) as f32 - 30.0) / 7.0).collect();
        let a = score_chunk::<4>(&k, hd, &q, [0, hd, 2 * hd, 3 * hd], 0.5);
        for r in 0..4 {
            assert_eq!(a[r], score_chunk::<1>(&k, hd, &q, [r * hd], 0.5)[0]);
        }
        // the chain of fused multiply-adds, key by key
        let mut want = 0f32;
        for i in 0..hd {
            want = k[i * CHUNK + 3].mul_add(q[hd + i], want);
        }
        assert_eq!(a[1][3], want * 0.5);
    }
}
