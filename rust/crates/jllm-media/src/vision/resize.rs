//! Port of `vision/Resize.java`: picture resizing for the image preprocessing, from llama.cpp's `img_tool`
//! (tools/mtmd/mtmd-image.cpp).
//!
//! Pillow-compatible separable resampling (bilinear, bicubic with a = -0.5, Lanczos 3) in 22-bit fixed point, so the
//! pixels a model sees are the ones Hugging Face's processors (which call Pillow) produce, and the ones llama.cpp
//! feeds its own copy of the encoder. Also the aspect-preserving size rules ("smart resize"), padding and cropping.
//!
//! Ported line by line, with the same `float` / `double` / `int` arithmetic as the Java code (sizes are `i32`, the
//! rule arithmetic is in `f32`) because the results must be llama.cpp-exact. There is no "area" algorithm in the
//! Java class (nor in `img_tool`, which only has bilinear, bicubic and Lanczos): none is ported.

use super::rgb::Rgb;
use crate::javamath::{round_f32, round_f64};
use jllm_base::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Algo {
    Bilinear,
    Bicubic,
    Lanczos,
}

/// How a picture is fitted into a target size. `None` stretches to the target; `Ceil` keeps the aspect ratio
/// (rounding the scaled size up) and centres the result on a canvas of the pad colour; `Nearest` does the same
/// rounding to the nearest integer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pad {
    None,
    Ceil,
    Nearest,
}

const PRECISION_BITS: i32 = 32 - 8 - 2;

/// A target size in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Size {
    pub width: i32,
    pub height: i32,
}

impl Size {
    pub fn new(width: i32, height: i32) -> Size {
        Size { width, height }
    }
}

/// `align_size`: sizes are multiples of this; `min_pixels` / `max_pixels`: 0 = none; `longest_edge`: 0 = off, else
/// the longer side is scaled to this first (before min / max pixels).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SizeRule {
    pub align_size: i32,
    pub min_pixels: i32,
    pub max_pixels: i32,
    pub longest_edge: i32,
}

/// The size of the resized picture when the aspect ratio is kept and both sides are multiples of `align_size`
/// ("smart_resize" of the Qwen-VL processors), within the pixel budget.
///
/// # Panics
/// When `align_size` is not positive (`IllegalArgumentException` in Java).
pub fn calc_size_preserved_ratio(input: Size, opts: SizeRule) -> Size {
    assert!(opts.align_size > 0, "align size must be positive");
    let (width, height) = (input.width, input.height);
    if width <= 0 || height <= 0 {
        return Size::new(0, 0);
    }
    let f = opts.align_size;
    let (mut w_bar, mut h_bar);
    if opts.longest_edge > 0 {
        let scale = (opts.longest_edge as f32 / width as f32).min(opts.longest_edge as f32 / height as f32);
        w_bar = ceil_by(width as f32 * scale, f);
        h_bar = ceil_by(height as f32 * scale, f);
    } else {
        w_bar = f.max(round_by(width as f32, f));
        h_bar = f.max(round_by(height as f32, f));
    }
    if opts.max_pixels > 0 && i64::from(h_bar) * i64::from(w_bar) > i64::from(opts.max_pixels) {
        let beta = ((height as f32 * width as f32 / opts.max_pixels as f32) as f64).sqrt() as f32;
        h_bar = f.max(floor_by(height as f32 / beta, f));
        w_bar = f.max(floor_by(width as f32 / beta, f));
    } else if opts.min_pixels > 0 && i64::from(h_bar) * i64::from(w_bar) < i64::from(opts.min_pixels) {
        let beta = ((opts.min_pixels as f32 / (height as f32 * width as f32)) as f64).sqrt() as f32;
        h_bar = ceil_by(height as f32 * beta, f);
        w_bar = ceil_by(width as f32 * beta, f);
    }
    Size::new(w_bar, h_bar)
}

fn round_by(x: f32, f: i32) -> i32 {
    // std::round: half away from zero (x >= 0 here)
    (round_f64(f64::from(x / f as f32)) as i32).wrapping_mul(f)
}

fn ceil_by(x: f32, f: i32) -> i32 {
    ((f64::from(x / f as f32)).ceil() as i32).wrapping_mul(f)
}

fn floor_by(x: f32, f: i32) -> i32 {
    ((f64::from(x / f as f32)).floor() as i32).wrapping_mul(f)
}

/// Resizes `src` to `target` the way `img_tool::resize` does. `pad_color` fills the canvas of a padded resize
/// (`None` = black).
///
/// # Errors
/// A target side outside 1..=65536 (`IllegalArgumentException` in Java).
pub fn resize(src: &Rgb, target: Size, algo: Algo, pad: Pad, pad_color: Option<[i32; 3]>) -> Result<Rgb> {
    if target.width as i64 == src.width as i64 && target.height as i64 == src.height as i64 {
        return Ok(src.clone());
    }
    if pad == Pad::None {
        return resize_pillow(src, target.width, target.height, algo);
    }
    let scale_w = target.width as f32 / src.width as f32;
    let scale_h = target.height as f32 / src.height as f32;
    let scale = scale_w.min(scale_h);
    let (new_w, new_h) = if pad == Pad::Nearest {
        (round_f32(src.width as f32 * scale), round_f32(src.height as f32 * scale))
    } else {
        (f64::from(src.width as f32 * scale).ceil() as i32, f64::from(src.height as f32 * scale).ceil() as i32)
    };
    let new_w = new_w.min(target.width);
    let new_h = new_h.min(target.height);
    let resized = resize_pillow(src, new_w, new_h, algo)?;
    let (tw, th) = (target.width as usize, target.height as usize);
    let mut dst = vec![0u8; 3 * tw * th];
    if let Some(c) = pad_color {
        for px in dst.chunks_exact_mut(3) {
            px[0] = c[0] as u8;
            px[1] = c[1] as u8;
            px[2] = c[2] as u8;
        }
    }
    let (ox, oy) = if pad == Pad::Nearest {
        (round_f32((target.width - new_w) as f32 / 2.0), round_f32((target.height - new_h) as f32 / 2.0))
    } else {
        ((target.width - new_w) / 2, (target.height - new_h) / 2)
    };
    for y in 0..new_h {
        let dy = y + oy;
        if dy < 0 || dy >= target.height {
            continue;
        }
        for x in 0..new_w {
            let dx = x + ox;
            if dx < 0 || dx >= target.width {
                continue;
            }
            let s = 3 * (y as usize * new_w as usize + x as usize);
            let d = 3 * (dy as usize * tw + dx as usize);
            dst[d..d + 3].copy_from_slice(&resized.data[s..s + 3]);
        }
    }
    Rgb::new(tw, th, dst)
}

/// The `w x h` part of `src` at `(x, y)`.
///
/// # Errors
/// A part that is not inside the picture (`IllegalArgumentException` in Java).
pub fn crop(src: &Rgb, x: i32, y: i32, w: i32, h: i32) -> Result<Rgb> {
    if x < 0
        || y < 0
        || w <= 0
        || h <= 0
        || i64::from(x) + i64::from(w) > src.width as i64
        || i64::from(y) + i64::from(h) > src.height as i64
    {
        return Err(Error::invalid(format!("crop {w}x{h} at {x},{y} of {}x{}", src.width, src.height)));
    }
    let (x, y, w, h) = (x as usize, y as usize, w as usize, h as usize);
    let mut d = vec![0u8; 3 * w * h];
    for i in 0..h {
        let s = 3 * ((y + i) * src.width + x);
        d[3 * i * w..3 * (i + 1) * w].copy_from_slice(&src.data[s..s + 3 * w]);
    }
    Rgb::new(w, h, d)
}

// ------------------------------------------------------------------ Pillow resampling

fn filter(algo: Algo, x: f64) -> f64 {
    if algo == Algo::Lanczos {
        if (-3.0..3.0).contains(&x) {
            return sinc(x) * sinc(x / 3.0);
        }
        return 0.0;
    }
    let x = if x < 0.0 { -x } else { x };
    if algo == Algo::Bilinear {
        return if x < 1.0 { 1.0 - x } else { 0.0 };
    }
    let a = -0.5;
    if x < 1.0 {
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    }
    if x < 2.0 {
        return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    }
    0.0
}

fn sinc(v: f64) -> f64 {
    if v == 0.0 {
        return 1.0;
    }
    let pi_v = v * std::f64::consts::PI;
    pi_v.sin() / pi_v
}

/// Filter weights of one dimension in fixed point; `bounds[2*xx]` = first input pixel, `[2*xx+1]` = count.
struct Weights {
    ksize: usize,
    bounds: Vec<i32>,
    weights: Vec<i32>,
}

fn precompute(algo: Algo, in_size: i32, out_size: i32) -> Weights {
    let filter_support = match algo {
        Algo::Bilinear => 1.0,
        Algo::Bicubic => 2.0,
        Algo::Lanczos => 3.0,
    };
    let scale = f64::from(in_size) / f64::from(out_size);
    let filterscale = scale.max(1.0);
    let support = filter_support * filterscale;
    let ksize = (support.ceil() as i32 * 2 + 1) as usize;
    let out_n = out_size as usize;
    let mut pre = vec![0f64; out_n * ksize];
    let mut bounds = vec![0i32; out_n * 2];
    for xx in 0..out_n {
        let center = (xx as f64 + 0.5) * scale;
        let mut ww = 0.0;
        let ss = 1.0 / filterscale;
        let mut xmin = (center - support + 0.5) as i32;
        if xmin < 0 {
            xmin = 0;
        }
        let mut xmax = (center + support + 0.5) as i32;
        if xmax > in_size {
            xmax = in_size;
        }
        xmax -= xmin;
        for x in 0..xmax {
            let w = filter(algo, (f64::from(x + xmin) - center + 0.5) * ss);
            pre[xx * ksize + x as usize] = w;
            ww += w;
        }
        for x in 0..xmax {
            if ww != 0.0 {
                pre[xx * ksize + x as usize] /= ww;
            }
        }
        bounds[xx * 2] = xmin;
        bounds[xx * 2 + 1] = xmax;
    }
    let fxp = (1u64 << PRECISION_BITS) as f64;
    let weights = pre
        .iter()
        .map(|&p| {
            let rounded = p * fxp + if p < 0.0 { -0.5 } else { 0.5 };
            rounded as i32 // truncation toward zero, like Pillow
        })
        .collect();
    Weights { ksize, bounds, weights }
}

fn clip8(v: i32) -> u8 {
    if v < 0 { 0 } else { v.min(255) as u8 }
}

/// Pillow's two-pass resampling: horizontal, then vertical, each a pass over the pixels with the weights above.
fn resize_pillow(img: &Rgb, tw: i32, th: i32, algo: Algo) -> Result<Rgb> {
    if tw <= 0 || tw > 65536 || th <= 0 || th > 65536 {
        return Err(Error::invalid(format!("resize target {tw}x{th} is out of range (max 65536)")));
    }
    let (sw, sh) = (img.width, img.height);
    let (tw_u, th_u) = (tw as usize, th as usize);
    let need_h = tw_u != sw;
    let need_v = th_u != sh;
    let mut cur: Vec<u8> = Vec::new();
    let mut cur_ref: &[u8] = &img.data;
    let mut cur_w = sw;
    let half = 1i32 << (PRECISION_BITS - 1);
    if need_h {
        let wh = precompute(algo, sw as i32, tw);
        let mut out = vec![0u8; tw_u * sh * 3];
        for yy in 0..sh {
            let src_row = yy * sw * 3;
            let dst_row = yy * tw_u * 3;
            for xx in 0..tw_u {
                let xmin = wh.bounds[xx * 2] as usize;
                let xcnt = wh.bounds[xx * 2 + 1] as usize;
                let kb = xx * wh.ksize;
                let (mut s0, mut s1, mut s2) = (half, half, half);
                let mut p = src_row + xmin * 3;
                for x in 0..xcnt {
                    let k = wh.weights[kb + x];
                    s0 = s0.wrapping_add(i32::from(cur_ref[p]).wrapping_mul(k));
                    s1 = s1.wrapping_add(i32::from(cur_ref[p + 1]).wrapping_mul(k));
                    s2 = s2.wrapping_add(i32::from(cur_ref[p + 2]).wrapping_mul(k));
                    p += 3;
                }
                out[dst_row + xx * 3] = clip8(s0 >> PRECISION_BITS);
                out[dst_row + xx * 3 + 1] = clip8(s1 >> PRECISION_BITS);
                out[dst_row + xx * 3 + 2] = clip8(s2 >> PRECISION_BITS);
            }
        }
        cur = out;
        cur_ref = &cur;
        cur_w = tw_u;
    }
    if need_v {
        let wv = precompute(algo, sh as i32, th);
        let row_elems = cur_w * 3;
        let mut out = vec![0u8; row_elems * th_u];
        let mut acc = vec![0i32; row_elems];
        for yy in 0..th_u {
            let ymin = wv.bounds[yy * 2] as usize;
            let ycnt = wv.bounds[yy * 2 + 1] as usize;
            acc.fill(half);
            for y in 0..ycnt {
                let w = wv.weights[yy * wv.ksize + y];
                let base = (ymin + y) * row_elems;
                let row = &cur_ref[base..base + row_elems];
                for (a, &v) in acc.iter_mut().zip(row) {
                    *a = a.wrapping_add(i32::from(v).wrapping_mul(w));
                }
            }
            let dst = yy * row_elems;
            for i in 0..row_elems {
                out[dst + i] = clip8(acc[i] >> PRECISION_BITS);
            }
        }
        cur = out;
    }
    let data = if need_h || need_v { cur } else { img.data.clone() };
    Rgb::new(tw_u, th_u, data)
}
