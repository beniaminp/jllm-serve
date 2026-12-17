//! Port of `diffusion/Rng.java`: the counter-based SplitMix64 stream and Box-Muller normals of image generation.
//!
//! Output `i` (1-based) is `mix(seed + i · 0x9E3779B97F4A7C15)` with the usual SplitMix64 finalizer; a uniform in
//! `(0, 1)` is `((out >>> 11) + 0.5) · 2⁻⁵³`; two uniforms give a normal pair with Box-Muller, rounded to `f32`.
//! The Java `long` arithmetic wraps, so every multiply and add here is explicit `wrapping_*`.

#![forbid(unsafe_code)]

const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

/// The seeded random source of image generation (Java `Rng`).
#[derive(Clone, Debug)]
pub struct Rng {
    seed: u64,
    counter: u64,
    have_spare: bool,
    spare: f32,
}

impl Rng {
    pub fn new(seed: i64) -> Rng {
        Rng { seed: seed as u64, counter: 0, have_spare: false, spare: 0.0 }
    }

    fn next(&mut self) -> u64 {
        self.counter = self.counter.wrapping_add(1);
        let mut z = self.seed.wrapping_add(self.counter.wrapping_mul(GOLDEN));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        let out = self.next() >> 11;
        (out as f64 + 0.5) * 2f64.powi(-53)
    }

    /// The next `n` standard normal numbers.
    pub fn normal(&mut self, n: usize) -> Vec<f32> {
        let mut out = vec![0f32; n];
        let mut i = 0usize;
        if self.have_spare && n > 0 {
            out[i] = self.spare;
            i += 1;
            self.have_spare = false;
        }
        while i < n {
            let u1 = self.uniform();
            let u2 = self.uniform();
            let r = (-2.0 * u1.ln()).sqrt();
            let th = 2.0 * std::f64::consts::PI * u2;
            out[i] = (r * th.cos()) as f32;
            i += 1;
            let z1 = (r * th.sin()) as f32;
            if i < n {
                out[i] = z1;
                i += 1;
            } else {
                self.spare = z1;
                self.have_spare = true;
            }
        }
        out
    }
}
