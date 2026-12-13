//! Kernel levels and CPU feature detection: the `jllm_cpu_level` / `detect_level` part of `jllm_cpu.c`.
//!
//! The levels are not supersets of each other (AVX-512 VNNI does not imply AVX-VNNI), so [`Level::supported`] asks for
//! each one. `is_x86_feature_detected!` replaces the C code's cpuid + xgetbv; on aarch64 Linux and macOS the standard
//! library detects `dotprod` at run time (the AArch64 levels compile here but cannot run on an x86 machine).

use std::sync::atomic::{AtomicU8, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Level {
    /// Portable Rust; the reference every other level is checked against.
    Scalar = 0,
    /// AArch64 NEON: `smull` + `sadalp`.
    Neon = 1,
    /// AArch64 `sdot` (ARMv8.2 FEAT_DotProd: Apple M1 and later, Cortex-A76+, Neoverse N1+, Graviton 2+).
    NeonDotprod = 2,
    /// x86-64 AVX2: `vpmaddubsw` + `vpmaddwd`.
    Avx2 = 3,
    /// x86-64 AVX-VNNI (the VEX form of `vpdpbusd`, 256-bit).
    AvxVnni = 4,
    /// x86-64 AVX-512 VNNI (`vpdpbusd` on 256-bit registers with the EVEX encoding).
    Avx512Vnni = 5,
}

impl Level {
    pub const ALL: [Level; 6] =
        [Level::Scalar, Level::Neon, Level::NeonDotprod, Level::Avx2, Level::AvxVnni, Level::Avx512Vnni];

    /// The names `jllm_cpu_level_name` reports.
    pub const fn name(self) -> &'static str {
        match self {
            Level::Scalar => "scalar",
            Level::Neon => "neon",
            Level::NeonDotprod => "neon-dotprod",
            Level::Avx2 => "avx2",
            Level::AvxVnni => "avx-vnni",
            Level::Avx512Vnni => "avx512-vnni",
        }
    }

    fn from_u8(v: u8) -> Option<Level> {
        Level::ALL.get(v as usize).copied()
    }

    /// Whether this CPU can run the level (and this build contains it).
    pub fn supported(self) -> bool {
        match self {
            Level::Scalar => true,
            #[cfg(target_arch = "x86_64")]
            Level::Avx2 => {
                is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")
            }
            #[cfg(target_arch = "x86_64")]
            Level::AvxVnni => Level::Avx2.supported() && is_x86_feature_detected!("avxvnni"),
            #[cfg(target_arch = "x86_64")]
            Level::Avx512Vnni => {
                Level::Avx2.supported()
                    && is_x86_feature_detected!("avx512f")
                    && is_x86_feature_detected!("avx512bw")
                    && is_x86_feature_detected!("avx512vl")
                    && is_x86_feature_detected!("avx512vnni")
            }
            #[cfg(target_arch = "aarch64")]
            Level::Neon => true,
            #[cfg(target_arch = "aarch64")]
            Level::NeonDotprod => std::arch::is_aarch64_feature_detected!("dotprod"),
            _ => false,
        }
    }

    /// Every level this CPU can run, scalar first.
    pub fn all_supported() -> Vec<Level> {
        Level::ALL.into_iter().filter(|l| l.supported()).collect()
    }

    /// The best level of this CPU (`jllm_cpu_detected_level`): AVX-512 VNNI, else AVX-VNNI, else AVX2, else scalar
    /// on x86-64; dotprod, else NEON on AArch64.
    pub fn detected() -> Level {
        Level::ALL.into_iter().rev().find(|l| l.supported()).unwrap_or(Level::Scalar)
    }

    /// The level the kernels use when the caller does not name one: [`Level::detected`] unless [`Level::set_active`]
    /// lowered it.
    pub fn active() -> Level {
        Level::from_u8(ACTIVE.load(Ordering::Relaxed)).unwrap_or_else(Level::detected)
    }

    /// Selects the level of [`Level::active`] (`jllm_cpu_set_level`, for tests and benchmarks); a level this CPU cannot
    /// run is refused. Returns the active level afterwards.
    pub fn set_active(level: Level) -> Level {
        if level.supported() {
            ACTIVE.store(level as u8, Ordering::Relaxed);
        }
        Level::active()
    }

    /// Back to [`Level::detected`].
    pub fn reset_active() {
        ACTIVE.store(UNSET, Ordering::Relaxed);
    }
}

const UNSET: u8 = 255;
static ACTIVE: AtomicU8 = AtomicU8::new(UNSET);

impl std::fmt::Display for Level {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detection_is_consistent() {
        let all = Level::all_supported();
        assert_eq!(all[0], Level::Scalar);
        assert!(all.contains(&Level::detected()));
        assert!(Level::detected().supported());
        // the levels of the other architecture are never reported
        #[cfg(target_arch = "x86_64")]
        assert!(!Level::Neon.supported() && !Level::NeonDotprod.supported());
        println!("levels here: {}", all.iter().map(|l| l.name()).collect::<Vec<_>>().join(", "));
    }

    #[test]
    fn unsupported_level_is_refused() {
        #[cfg(target_arch = "x86_64")]
        {
            let before = Level::active();
            assert_eq!(Level::set_active(Level::Neon), before);
        }
    }
}
