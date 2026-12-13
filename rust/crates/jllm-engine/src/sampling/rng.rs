//! `java.util.SplittableRandom` of Java 17+, bit for bit (docs/30 §30.6).
//!
//! The sampler draws one `nextDouble()` per token, so a request's `seed` decides the text only if this generator
//! gives Java's numbers: SplitMix64 (a counter that grows by an odd `gamma`, then a 64-bit mixing function) and
//! Java's conversion of 53 random bits to a double. No crate does exactly this. Only the parts the engine uses are
//! here: the seeded constructor, `nextLong`, `nextInt`, `nextInt(bound)`, `nextDouble` and `split`.
//!
//! `SplittableRandom()` (no seed) seeds from the process's entropy instead of Java's default generator: an unseeded
//! request is random in both and nothing can depend on its numbers.

use std::hash::{BuildHasher, Hasher};

const GOLDEN_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

/// Java's `SplittableRandom`.
#[derive(Clone, Debug)]
pub struct SplittableRandom {
    seed: u64,
    gamma: u64,
}

impl SplittableRandom {
    /// `new SplittableRandom(seed)`.
    pub fn new(seed: i64) -> Self {
        SplittableRandom { seed: seed as u64, gamma: GOLDEN_GAMMA }
    }

    /// `new SplittableRandom()`: a seed from the operating system's entropy (via `RandomState`).
    pub fn from_entropy() -> Self {
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u64(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos() as u64),
        );
        Self::new(h.finish() as i64)
    }

    fn with_gamma(seed: u64, gamma: u64) -> Self {
        SplittableRandom { seed, gamma }
    }

    fn mix64(mut z: u64) -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn mix32(mut z: u64) -> i32 {
        z = (z ^ (z >> 33)).wrapping_mul(0x62a9_d9ed_7997_05f5);
        ((z ^ (z >> 28)).wrapping_mul(0xcb24_d0a5_c88c_35b3) >> 32) as i32
    }

    fn mix_gamma(mut z: u64) -> u64 {
        z = (z ^ (z >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
        z = (z ^ (z >> 33)).wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        z = (z ^ (z >> 33)) | 1;
        let n = (z ^ (z >> 1)).count_ones();
        if n < 24 { z ^ 0xaaaa_aaaa_aaaa_aaaa } else { z }
    }

    fn next_seed(&mut self) -> u64 {
        self.seed = self.seed.wrapping_add(self.gamma);
        self.seed
    }

    /// `nextLong()`.
    pub fn next_long(&mut self) -> i64 {
        let s = self.next_seed();
        Self::mix64(s) as i64
    }

    /// `nextInt()`.
    pub fn next_int(&mut self) -> i32 {
        let s = self.next_seed();
        Self::mix32(s)
    }

    /// `nextInt(bound)` (`RandomSupport.boundedNextInt`): rejection sampling on the upper 31 bits; a power-of-two
    /// bound masks the low bits of `nextInt()` instead. `bound` must be positive.
    pub fn next_int_bounded(&mut self, bound: i32) -> i32 {
        assert!(bound > 0, "bound must be positive");
        let mut r = self.next_int();
        let m = bound - 1;
        if bound & m == 0 {
            r &= m;
        } else {
            let mut u = ((r as u32) >> 1) as i32;
            loop {
                r = u % bound;
                // `u + m - r < 0` in Java's wrapping int arithmetic: the draw fell into the incomplete last block
                if u.wrapping_add(m).wrapping_sub(r) >= 0 {
                    break;
                }
                u = ((self.next_int() as u32) >> 1) as i32;
            }
        }
        r
    }

    /// `nextDouble()`: 53 random bits times 2^-53, in `[0, 1)`.
    pub fn next_double(&mut self) -> f64 {
        ((self.next_long() as u64) >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// `split()`: a generator with its own seed and gamma, uncorrelated with this one.
    pub fn split(&mut self) -> SplittableRandom {
        let seed = self.next_long() as u64;
        let g = self.next_seed();
        SplittableRandom::with_gamma(seed, Self::mix_gamma(g))
    }
}
