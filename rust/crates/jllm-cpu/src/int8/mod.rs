//! The int8-activation dot products: `jllm_cpu.c` + `jllm_cpu_x86.inc` + `jllm_cpu_arm.inc` (replacing `NativeCpu`) and
//! the block kernels of `Int8Kernels`, `GgufInt8Kernels`, `KQuantKernels` for all 15 int8 block types.
//!
//! `out[i] (+)= dot(row r0 + i of w, x)`: the weight rows are read in place, the activation is an [`Activation`]
//! (natural int8 order). The kernel is picked by [`Level`] and block type from a table; levels that lack a kernel for a
//! type fall back to the scalar one (only Q2_K on AArch64: the C library has no Q2_K at all). See docs 07 §7.16 and
//! `rust/docs/05-cpu-kernels.md`.

pub mod common;
pub mod scalar;
#[cfg(target_arch = "aarch64")]
pub mod arm;
#[cfg(target_arch = "x86_64")]
pub mod x86;

use crate::act::Activation;
use crate::level::Level;
use common::{DotFn, QK, QK_K, X};
use jllm_formats::{QTensor, QType};

/// The block types that have an int8 kernel (Q4_0, Q8_0, Q4_0G, Q8_0G, Q4_K, Q5_K, Q6_K, Q4_1, Q5_0, Q5_1, IQ4_NL,
/// MXFP4, IQ4_XS, Q3_K and Q2_K). F16 / BF16 stay on the float kernels.
pub const TYPES: [QType; 15] = [
    QType::Q4_0,
    QType::Q8_0,
    QType::Q4_0G,
    QType::Q8_0G,
    QType::Q4_K,
    QType::Q5_K,
    QType::Q6_K,
    QType::Q4_1,
    QType::Q5_0,
    QType::Q5_1,
    QType::IQ4_NL,
    QType::MXFP4,
    QType::IQ4_XS,
    QType::Q3_K,
    QType::Q2_K,
];

pub fn type_supported(t: QType) -> bool {
    TYPES.contains(&t)
}

/// Whether `w` (for a split tensor both parts) can use the int8 kernels: a supported type with whole blocks per row.
pub fn supports(w: &QTensor) -> bool {
    if let (Some(a), Some(b)) = (w.first(), w.second()) {
        return supports(a) && supports(b);
    }
    type_supported(w.qtype()) && w.cols().is_multiple_of(w.qtype().block_size())
}

/// The kernel of a level for a type (scalar where the level has none).
pub fn kernel(level: Level, t: QType) -> DotFn {
    let k = match level {
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 => x86::avx2::kernel(t),
        #[cfg(target_arch = "x86_64")]
        Level::AvxVnni => x86::avxvnni::kernel(t),
        #[cfg(target_arch = "x86_64")]
        Level::Avx512Vnni => x86::avx512vnni::kernel(t),
        #[cfg(target_arch = "aarch64")]
        Level::Neon => arm::neon::kernel(t),
        #[cfg(target_arch = "aarch64")]
        Level::NeonDotprod => arm::dotprod::kernel(t),
        _ => None,
    };
    k.unwrap_or_else(|| scalar_kernel(t))
}

/// Whether `level` has its own (non-scalar) kernel for `t` (`jllm_cpu_has_type`).
pub fn has_kernel(level: Level, t: QType) -> bool {
    level == Level::Scalar && type_supported(t)
        || level != Level::Scalar && level.supported() && type_supported(t) && {
            let f = kernel(level, t) as usize;
            f != scalar_kernel(t) as usize
        }
}

fn scalar_kernel(t: QType) -> DotFn {
    use scalar::*;
    match t {
        QType::Q4_0 => q4_0,
        QType::Q8_0 => q8_0,
        QType::Q4_0G => q4_0g,
        QType::Q8_0G => q8_0g,
        QType::Q4_K => q4_k,
        QType::Q5_K => q5_k,
        QType::Q6_K => q6_k,
        QType::Q4_1 => q4_1,
        QType::Q5_0 => q5_0,
        QType::Q5_1 => q5_1,
        QType::IQ4_NL => iq4_nl,
        QType::MXFP4 => mxfp4,
        QType::IQ4_XS => iq4_xs,
        QType::Q3_K => q3_k,
        QType::Q2_K => q2_k,
        _ => panic!("no int8 kernel for {t}"),
    }
}

/// `out[i] (+)= dot(W[r0 + i, :], x)` for `i < r1 - r0` with the kernels of `level`. `x_block` is the first 32-block
/// of `act` the rows multiply (a MoE slot's offset). A split tensor is routed row by row.
///
/// Panics if the type has no int8 kernel, if `level` is not supported by this CPU, or if the slices are too short
/// (the kernels read raw pointers, so the checks here are what keeps them in bounds).
pub fn dot_rows(level: Level, w: &QTensor, r0: usize, r1: usize, act: &Activation, x_block: usize, out: &mut [f32], accumulate: bool) {
    assert!(level.supported(), "level {level} is not supported by this CPU");
    assert!(r0 <= r1 && r1 <= w.rows(), "rows {r0}..{r1} of {}", w.rows());
    assert!(out.len() >= r1 - r0, "output of {} floats for {} rows", out.len(), r1 - r0);
    let cols = w.cols();
    assert!(cols.is_multiple_of(QK), "{cols} columns");
    assert!((x_block + cols / QK) * QK <= act.len(), "activation of {} elements, rows need {}", act.len(), (x_block + cols / QK) * QK);
    if w.is_split() {
        for r in r0..r1 {
            let p = w.part_of(r);
            let pr = w.part_row(r);
            let mut v = [0f32];
            dot_rows(level, p, pr, pr + 1, act, x_block, &mut v, false);
            out[r - r0] = if accumulate { out[r - r0] + v[0] } else { v[0] };
        }
        return;
    }
    let t = w.qtype();
    assert!(supports(w), "no int8 kernel for {t} with {cols} columns");
    let f = kernel(level, t);
    let nb = if t.block_size() == QK_K { cols / QK_K } else { cols / QK };
    let row_bytes = w.blocks_per_row() * t.block_bytes();
    let data = w.data();
    let blocks_end = (w.rows()) * row_bytes;
    assert!(data.len() >= blocks_end, "tensor data of {} bytes, rows need {blocks_end}", data.len());
    let has_scales = t.scale_bytes() > 0;
    if has_scales {
        assert!(data.len() >= w.scale_offset(w.rows().saturating_sub(1)) + w.blocks_per_row() * 4);
    }
    let x = X {
        // SAFETY: x_block + cols / 32 blocks fit in the activation (asserted above)
        q: unsafe { act.q().as_ptr().add(x_block * QK) },
        d: unsafe { act.d().as_ptr().add(x_block) },
        s: unsafe { act.s().as_ptr().add(x_block) },
    };
    #[cfg(target_arch = "aarch64")]
    {
        let rowsf = match level {
            Level::Neon => arm::neon::rows(t),
            Level::NeonDotprod => arm::dotprod::rows(t),
            _ => None,
        };
        if let Some(rf) = rowsf {
            // SAFETY: the row range and activation were checked above, `out` holds `r1 - r0` floats, and the rows'
            // blocks and scales lie inside `data` (asserted above); the level is supported by this CPU.
            unsafe { rf(data.as_ptr(), w.scales_offset(), r0, r1, cols, &x, out.as_mut_ptr(), accumulate) };
            return;
        }
    }
    for r in r0..r1 {
        // SAFETY: row r's blocks and scales lie inside `data` (asserted above), the activation has the blocks the row
        // multiplies, and `level` is supported by this CPU, so the kernel's target features exist.
        let v = unsafe {
            let sc = if has_scales { data.as_ptr().add(w.scale_offset(r)) } else { std::ptr::null() };
            f(data.as_ptr().add(r * row_bytes), sc, nb, &x)
        };
        out[r - r0] = if accumulate { out[r - r0] + v } else { v };
    }
}

/// A dot product of one row (convenience for tests).
pub fn dot_row(level: Level, w: &QTensor, r: usize, act: &Activation, x_block: usize) -> f32 {
    let mut o = [0f32];
    dot_rows(level, w, r, r + 1, act, x_block, &mut o, false);
    o[0]
}
