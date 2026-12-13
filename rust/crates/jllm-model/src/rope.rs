//! Port of `model/RopeTable.java`, `Rope.java`, `RopePositions.java` and `InterleavedRope.java`.
//!
//! A [`RopeTable`] says which leading part of each head rotates, with which base, scaling and pairing; [`Rope`] turns
//! it into the cos/sin table of a context length. Entry `i` of position `p` is `p * inv_freq[i]` with
//! `inv_freq[i] = theta^(-2i/rotary_dim)` rescaled for long-context models ([`inv_freq`]) and the table multiplied by
//! the scaling's [`amplitude`]. The table does not know how a head pairs its dimensions (see [`Pairing`]).
//!
//! `Math.cos` / `Math.sin` / `Math.pow` of the JVM and Rust's libm may differ in the last bit of the `f64`; the
//! `f32` tables are compared against the Java ones in `tests/arch_golden.rs` (docs/04 §4.8).
#![forbid(unsafe_code)]

use crate::scaling::Scaling;
use jllm_base::{Error, Result};

/// Which dimensions of a head form a rotated pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pairing {
    /// Rotate-half: `i` with `i + rotary_dim/2` (Llama and most families).
    Half,
    /// Adjacent: `2i` with `2i + 1` (GLM, the DeepSeek rotary slice).
    Interleaved,
}

impl Pairing {
    /// `HALF` / `INTERLEAVED` as Java prints the enum.
    pub fn name(self) -> &'static str {
        match self {
            Pairing::Half => "HALF",
            Pairing::Interleaved => "INTERLEAVED",
        }
    }
}

/// One rotary position embedding.
///
/// `mrope`: Qwen-VL's multimodal RoPE: rotary pairs per axis (time, height, width), summing to `rotary_dim / 2`; empty
/// for a text-only rotary embedding. `active_pairs`: how many of the leading `rotary_dim / 2` pairs carry a frequency;
/// the rest rotate by 0 (Gemma 4's proportional RoPE).
#[derive(Clone, Debug, PartialEq)]
pub struct RopeTable {
    pub rotary_dim: usize,
    pub theta: f64,
    pub scaling: Scaling,
    pub pairing: Pairing,
    pub mrope: Vec<i32>,
    pub mrope_interleaved: bool,
    pub active_pairs: usize,
}

impl RopeTable {
    /// The full constructor with the checks of the Java record's compact constructor.
    pub fn new(rotary_dim: usize, theta: f64, scaling: Scaling, pairing: Pairing, mrope: Vec<i32>, mrope_interleaved: bool, active_pairs: usize) -> Result<RopeTable> {
        if rotary_dim < 2 || !rotary_dim.is_multiple_of(2) || theta.is_nan() || theta <= 0.0 {
            return Err(Error::invalid(format!(
                "invalid rope table: rotaryDim={rotary_dim} theta={}",
                jllm_base::javafmt::double_to_string(theta)
            )));
        }
        if !mrope.is_empty() && (mrope.len() != 3 || mrope.iter().map(|&x| i64::from(x)).sum::<i64>() != (rotary_dim / 2) as i64) {
            return Err(Error::invalid(format!(
                "mrope sections [{}] must be three numbers summing to {}",
                mrope.iter().map(i32::to_string).collect::<Vec<_>>().join(", "),
                rotary_dim / 2
            )));
        }
        if active_pairs > rotary_dim / 2 {
            return Err(Error::invalid(format!("active rotary pairs {active_pairs} of {}", rotary_dim / 2)));
        }
        Ok(RopeTable { rotary_dim, theta, scaling, pairing, mrope, mrope_interleaved, active_pairs })
    }

    /// A table without sections whose pairs all carry a frequency.
    pub fn simple(rotary_dim: usize, theta: f64, scaling: Scaling, pairing: Pairing) -> Result<RopeTable> {
        RopeTable::new(rotary_dim, theta, scaling, pairing, Vec::new(), false, rotary_dim / 2)
    }

    /// With sections (Qwen-VL) and all pairs active.
    pub fn with_mrope(rotary_dim: usize, theta: f64, scaling: Scaling, pairing: Pairing, mrope: Vec<i32>, interleaved: bool) -> Result<RopeTable> {
        RopeTable::new(rotary_dim, theta, scaling, pairing, mrope, interleaved, rotary_dim / 2)
    }
}

/// The cos/sin table of one [`RopeTable`] over a context length.
#[derive(Clone, Debug)]
pub struct Rope {
    /// `[ctx * rotary_dim/2]` cosines.
    pub cos: Vec<f32>,
    /// `[ctx * rotary_dim/2]` sines.
    pub sin: Vec<f32>,
}

impl Rope {
    /// A plain table: `rotary_dim/2` frequencies `theta^(-2i/rotary_dim)`, no scaling.
    pub fn plain(rotary_dim: usize, theta: f64, ctx: usize) -> Result<Rope> {
        Ok(Rope::new(&RopeTable::simple(rotary_dim, theta, Scaling::None, Pairing::Half)?, ctx))
    }

    /// The table of `t` for `ctx` positions.
    pub fn new(t: &RopeTable, ctx: usize) -> Rope {
        let half = t.rotary_dim / 2;
        let mut cos = vec![0f32; ctx * half];
        let mut sin = vec![0f32; ctx * half];
        let inv = inv_freq_of(t, ctx);
        let amp = amplitude(&t.scaling);
        for i in 0..half {
            let freq = inv[i];
            for p in 0..ctx {
                let a = p as f64 * freq;
                cos[p * half + i] = (a.cos() * amp) as f32;
                sin[p * half + i] = (a.sin() * amp) as f32;
            }
        }
        Rope { cos, sin }
    }

    /// The cos/sin rows of slots `[from, ctx)`, laid out like [`Rope::cos`] (row `i - from` at `(i - from) * half`),
    /// when the position of slot `i` pair `j` is `p.position(i, j)` instead of `i` ([`RopePositions`]); `None` gives
    /// the plain table's rows. A backend whose table sits in device memory copies these rows over its own.
    pub fn rows(t: &RopeTable, ctx: usize, from: usize, p: Option<&RopePositions>, cos: &mut [f32], sin: &mut [f32]) {
        let half = t.rotary_dim / 2;
        let inv = inv_freq_of(t, ctx);
        let amp = amplitude(&t.scaling);
        for i in from..ctx {
            let o = (i - from) * half;
            for j in 0..half {
                let pos = p.map_or(i as i32, |p| p.position(i, j));
                let a = f64::from(pos) * inv[j];
                cos[o + j] = (a.cos() * amp) as f32;
                sin[o + j] = (a.sin() * amp) as f32;
            }
        }
    }

    /// Replaces the rows of slots `[from, ctx)` of this table ([`Rope::rows`]); `ctx` is the table's context.
    pub fn refill(&mut self, t: &RopeTable, ctx: usize, from: usize, p: Option<&RopePositions>) {
        let half = t.rotary_dim / 2;
        let n = (ctx - from) * half;
        let mut c = vec![0f32; n];
        let mut s = vec![0f32; n];
        Rope::rows(t, ctx, from, p, &mut c, &mut s);
        self.cos[from * half..from * half + n].copy_from_slice(&c);
        self.sin[from * half..from * half + n].copy_from_slice(&s);
    }
}

/// Multiplier of cos and sin (so of `q.k` squared): LongRoPE's [`attention_factor`], YaRN's `attention_factor` or else
/// `yarn_get_mscale(factor, mscale) / yarn_get_mscale(factor, mscale_all_dim)`, 1 for every other scaling.
pub fn amplitude(s: &Scaling) -> f64 {
    match s {
        Scaling::LongRope { .. } => attention_factor(s),
        Scaling::Yarn { factor, mscale, mscale_all_dim, attention_factor, .. } => {
            if *attention_factor > 0.0 {
                *attention_factor
            } else {
                yarn_mscale(*factor, *mscale) / yarn_mscale(*factor, *mscale_all_dim)
            }
        }
        _ => 1.0,
    }
}

/// LongRoPE's multiplier on cos and sin: `attention_factor` if given, else 1 for `factor <= 1`, else
/// `sqrt(1 + ln(factor) / ln(original_max_position_embeddings))`. Other scalings give 1.
pub fn attention_factor(s: &Scaling) -> f64 {
    match s {
        Scaling::LongRope { factor, original_max_positions, attention_factor, .. } => {
            if *attention_factor > 0.0 {
                *attention_factor
            } else if *factor <= 1.0 {
                1.0
            } else {
                (1.0 + factor.ln() / f64::from(*original_max_positions).ln()).sqrt()
            }
        }
        _ => 1.0,
    }
}

/// The `rotary_dim/2` inverse frequencies of `t` for a context of `ctx` tokens; the pairs from `active_pairs` on are 0.
pub fn inv_freq_of(t: &RopeTable, ctx: usize) -> Vec<f64> {
    let mut f = inv_freq(t.rotary_dim, t.theta, &t.scaling, ctx);
    if t.active_pairs < f.len() {
        for x in &mut f[t.active_pairs..] {
            *x = 0.0;
        }
    }
    f
}

/// The `rotary_dim/2` inverse frequencies. Plain RoPE: `theta^(-2i/rotary_dim)`. `Linear`: divided by the factor.
/// `Llama3` (transformers' `_compute_llama3_parameters`): each frequency is treated by its wavelength `2π/f`: short
/// wavelengths are kept, long ones divided by `factor`, in between blended. `LongRope`: `1 / (ext[i] * theta^(2i/dim))`
/// with `ext` the long factors when `ctx` exceeds `original_max_position_embeddings`, else the short ones. `Yarn`:
/// [`yarn_inv_freq`].
pub fn inv_freq(rotary_dim: usize, theta: f64, scaling: &Scaling, ctx: usize) -> Vec<f64> {
    let half = rotary_dim / 2;
    let mut f: Vec<f64> = (0..half).map(|i| 1.0 / theta.powf((2.0 * i as f64) / rotary_dim as f64)).collect();
    match scaling {
        Scaling::None => {}
        Scaling::Identity => return vec![0.0; half], // frequency 0: cos 1, sin 0
        Scaling::Linear { factor } => {
            for x in &mut f {
                *x /= factor;
            }
        }
        Scaling::Llama3 { factor, low_freq_factor, high_freq_factor, original_max_positions } => {
            let orig = f64::from(*original_max_positions);
            let low_wavelen = orig / low_freq_factor;
            let high_wavelen = orig / high_freq_factor;
            for x in &mut f {
                let wavelen = 2.0 * std::f64::consts::PI / *x;
                if wavelen < high_wavelen {
                    continue;
                }
                if wavelen > low_wavelen {
                    *x /= factor;
                } else {
                    let span = high_freq_factor - low_freq_factor;
                    let smooth = if span > 0.0 { (orig / wavelen - low_freq_factor) / span } else { 0.0 };
                    *x = (1.0 - smooth) * *x / factor + smooth * *x;
                }
            }
        }
        Scaling::LongRope { original_max_positions, short_factor, long_factor, .. } => {
            let ext = if ctx as i64 > i64::from(*original_max_positions) { long_factor } else { short_factor };
            for (i, x) in f.iter_mut().enumerate() {
                *x = 1.0 / (ext[i] * theta.powf((2.0 * i as f64) / rotary_dim as f64));
            }
        }
        Scaling::Yarn { factor, original_max_positions, beta_fast, beta_slow, truncate, .. } => {
            return yarn_inv_freq(rotary_dim, theta, *factor, *original_max_positions, *beta_fast, *beta_slow, *truncate);
        }
    }
    f
}

/// `yarn_get_mscale`: `0.1 * mscale * ln(scale) + 1`, and 1 when `scale <= 1`.
pub fn yarn_mscale(scale: f64, mscale: f64) -> f64 {
    if scale <= 1.0 { 1.0 } else { 0.1 * mscale * scale.ln() + 1.0 }
}

/// `yarn_find_correction_dim`: the dimension whose wavelength makes `rotations` turns in `orig_max`.
fn yarn_correction_dim(rotations: f64, dim: usize, base: f64, orig_max: i32) -> f64 {
    dim as f64 * (f64::from(orig_max) / (rotations * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln())
}

/// YaRN inverse frequencies (`DeepseekV2YarnRotaryEmbedding`): pair `i` below the correction range keeps the plain
/// frequency (extrapolation), above it the frequency is divided by `factor` (interpolation), in between a linear ramp.
/// The range is `[max(floor(dim_fast), 0), min(ceil(dim_slow), dim-1)]`; `truncate = false` keeps it fractional.
pub fn yarn_inv_freq(dim: usize, base: f64, factor: f64, orig_max: i32, beta_fast: f64, beta_slow: f64, truncate: bool) -> Vec<f64> {
    let half = dim / 2;
    let low_dim = yarn_correction_dim(beta_fast, dim, base, orig_max);
    let high_dim = yarn_correction_dim(beta_slow, dim, base, orig_max);
    // Math.max / Math.min on doubles: a NaN stays NaN, which f64::max would swallow
    let jmax = |a: f64, b: f64| if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) };
    let jmin = |a: f64, b: f64| if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) };
    let low = jmax(if truncate { low_dim.floor() } else { low_dim }, 0.0);
    let mut high = jmin(if truncate { high_dim.ceil() } else { high_dim }, (dim as f64) - 1.0);
    if low == high {
        high += 0.001; // prevent a singularity
    }
    (0..half)
        .map(|i| {
            let e = (2.0 * i as f64) / dim as f64;
            let extra = 1.0 / base.powf(e);
            let inter = 1.0 / (factor * base.powf(e));
            let ramp = jmin(jmax((i as f64 - low) / (high - low), 0.0), 1.0);
            inter * ramp + extra * (1.0 - ramp)
        })
        .collect()
}

/// The rotary positions of a sequence that does not simply count its cache slots: Qwen-VL's multimodal RoPE
/// ("M-RoPE"). Each rotary pair of a head is turned by the position of one of three axes: time `t`, row `h` and column
/// `w`. A text token has the same position on all three; an image token keeps `t` at the image's start and counts rows
/// and columns, and the text after an image continues from the largest position the image used. A backend takes it as
/// a table: [`Rope::rows`] fills the cos/sin rows of the slots from it.
///
/// Qwen3-VL interleaves the axes over the pairs and has a fourth ("extra") position `e`, used by the pairs the three
/// axes do not reach. Slots at or after `t.len()` are text after the last known token: slot `i` has position
/// `i - tail_shift` on all axes.
#[derive(Clone, Debug, PartialEq)]
pub struct RopePositions {
    pub t: Vec<i32>,
    pub h: Vec<i32>,
    pub w: Vec<i32>,
    /// The extra position of Qwen3-VL's interleaved layout, `None` = same as `t`.
    pub e: Option<Vec<i32>>,
    /// Rotary pairs per axis (`t, h, w`); they sum to the rotary dimension / 2.
    pub sections: [i32; 3],
    /// Qwen3-VL's layout: pair `j` uses axis `j % 3` while that axis still has pairs left (`j < 3 * sections[axis]`),
    /// else the extra position.
    pub interleaved: bool,
    /// Cache slots minus positions for the slots after the known ones.
    pub tail_shift: i32,
}

impl RopePositions {
    /// The constructor's consistency check of the Java record.
    pub fn new(t: Vec<i32>, h: Vec<i32>, w: Vec<i32>, e: Option<Vec<i32>>, sections: [i32; 3], interleaved: bool, tail_shift: i32) -> Result<RopePositions> {
        if t.len() != h.len() || t.len() != w.len() || e.as_ref().is_some_and(|e| e.len() != t.len()) {
            return Err(Error::invalid("inconsistent rope positions"));
        }
        Ok(RopePositions { t, h, w, e, sections, interleaved, tail_shift })
    }

    /// The axis (0 = t, 1 = h, 2 = w, 3 = extra) that rotary pair `pair` turns with.
    pub fn axis_of(&self, pair: usize) -> usize {
        let pair = pair as i64;
        let s = |a: usize| i64::from(self.sections[a]);
        if self.interleaved {
            let axis = (pair % 3) as usize;
            return if pair < 3 * s(axis) { axis } else { 3 };
        }
        if pair < s(0) {
            0
        } else if pair < s(0) + s(1) {
            1
        } else {
            2
        }
    }

    /// The position that rotary pair `pair` of slot `slot` turns by.
    pub fn position(&self, slot: usize, pair: usize) -> i32 {
        if slot >= self.t.len() {
            return (slot as i32).wrapping_sub(self.tail_shift);
        }
        match self.axis_of(pair) {
            0 => self.t[slot],
            1 => self.h[slot],
            2 => self.w[slot],
            _ => self.e.as_ref().map_or(self.t[slot], |e| e[slot]),
        }
    }
}

/// GLM rotary embedding (`InterleavedRope.rotate`): only the first `rotary_dim` dimensions of a head are rotated, and
/// the pairs are the adjacent elements `(2i, 2i+1)`:
///
/// ```text
/// x'[2i]   = x[2i]   * cos_i - x[2i+1] * sin_i
/// x'[2i+1] = x[2i+1] * cos_i + x[2i]   * sin_i
/// ```
///
/// Rotates the head at `v[off ..]` in place with the entries `cos[table_off ..]`, `sin[table_off ..]` of this position.
pub fn rotate_interleaved(v: &mut [f32], off: usize, rotary_dim: usize, cos: &[f32], sin: &[f32], table_off: usize) {
    for i in 0..rotary_dim / 2 {
        let a = v[off + 2 * i];
        let b = v[off + 2 * i + 1];
        let cs = cos[table_off + i];
        let sn = sin[table_off + i];
        v[off + 2 * i] = a * cs - b * sn;
        v[off + 2 * i + 1] = b * cs + a * sn;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_table_values() {
        // theta 10000, rotary 4: frequencies 1 and 0.01; position 3 -> angles 3 and 0.03
        let r = Rope::plain(4, 10000.0, 4).unwrap();
        assert_eq!(r.cos[3 * 2], 3f64.cos() as f32);
        assert_eq!(r.sin[3 * 2 + 1], 0.03f64.sin() as f32);
        assert_eq!(r.cos[0], 1.0);
    }

    #[test]
    fn invalid_tables() {
        assert_eq!(
            RopeTable::simple(3, 1.0, Scaling::None, Pairing::Half).unwrap_err().to_string(),
            "invalid rope table: rotaryDim=3 theta=1.0"
        );
        assert_eq!(
            RopeTable::with_mrope(8, 1.0, Scaling::None, Pairing::Half, vec![1, 1, 1], false).unwrap_err().to_string(),
            "mrope sections [1, 1, 1] must be three numbers summing to 4"
        );
    }

    #[test]
    fn mrope_axes() {
        let p = RopePositions::new(vec![0, 1], vec![0, 5], vec![0, 7], None, [2, 1, 1], false, 3).unwrap();
        assert_eq!([p.axis_of(0), p.axis_of(1), p.axis_of(2), p.axis_of(3)], [0, 0, 1, 2]);
        assert_eq!((p.position(1, 2), p.position(1, 3), p.position(9, 0)), (5, 7, 6));
        let q = RopePositions::new(vec![4], vec![5], vec![6], Some(vec![9]), [1, 1, 1], true, 0).unwrap();
        assert_eq!([q.axis_of(0), q.axis_of(1), q.axis_of(2), q.axis_of(3)], [0, 1, 2, 3]);
        assert_eq!(q.position(0, 3), 9);
    }

    #[test]
    fn interleaved_rotation() {
        let mut v = [1.0, 0.0, 0.0, 1.0, 7.0];
        let (c, s) = ([0.0f32, 1.0], [1.0f32, 0.0]);
        rotate_interleaved(&mut v, 0, 4, &c, &s, 0);
        assert_eq!(v, [0.0, 1.0, 0.0, 1.0, 7.0]);
    }
}
