//! Port of `vision/Preprocess.java`: a picture into the float images the vision transformer takes, the way
//! llama.cpp's `mtmd` does for each projector type (so the same file gives the same numbers):
//!
//! * `idefics3` (SmolVLM): the picture is fitted to a multiple of the tile size (512), cut into tiles, and a
//!   tile-sized overview of the whole picture is added;
//! * `gemma3`: one square image of the encoder's size, aspect ratio kept, black padding;
//! * Qwen-VL: one image whose sides are multiples of `patch * merge`, within a token budget, aspect ratio kept,
//!   black padding for the rounding.
//!
//! Pixels are scaled to [0, 1] and normalised with the file's mean and std.
//!
//! Java takes the `ClipModel` (the parsed mmproj file, work package V2); this port takes only the six numbers of it
//! the preprocessing reads, [`VisionParams`], so V2 builds one from the GGUF metadata.

use super::resize::{self, Algo, Pad, Size, SizeRule};
use super::rgb::Rgb;
use jllm_base::Result;

/// The projector types the preprocessing knows (`ClipModel.Projector`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Projector {
    Idefics3,
    Gemma3,
    Qwen2vl,
    Qwen25vl,
    Qwen3vl,
}

impl Projector {
    /// The `clip.projector_type` string of the GGUF file.
    pub fn id(self) -> &'static str {
        match self {
            Projector::Idefics3 => "idefics3",
            Projector::Gemma3 => "gemma3",
            Projector::Qwen2vl => "qwen2vl_merger",
            Projector::Qwen25vl => "qwen2.5vl_merger",
            Projector::Qwen3vl => "qwen3vl_merger",
        }
    }

    /// The projector with this `clip.projector_type`, if supported.
    pub fn of(id: &str) -> Option<Projector> {
        [Projector::Idefics3, Projector::Gemma3, Projector::Qwen2vl, Projector::Qwen25vl, Projector::Qwen3vl].into_iter().find(|p| p.id() == id)
    }
}

/// What `Preprocess` reads from the projector file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisionParams {
    pub projector: Projector,
    /// `clip.vision.image_size`
    pub image_size: i32,
    /// `clip.vision.patch_size`
    pub patch_size: i32,
    /// merge factor (`spatial_merge_size`, or `scale_factor` for idefics3 / gemma3)
    pub n_merge: i32,
    /// `clip.vision.preproc_image_size` (0 = absent)
    pub image_longest_edge: i32,
    /// `clip.vision.image_mean`
    pub mean: [f32; 3],
    /// `clip.vision.image_std`
    pub std: [f32; 3],
}

/// A normalised float image, `height x width` pixels, 3 floats (R, G, B) per pixel, row by row.
#[derive(Debug, Clone, PartialEq)]
pub struct Pixels {
    pub width: usize,
    pub height: usize,
    pub hwc: Vec<f32>,
}

/// The result: the images to encode (`tiles` in row-major grid order; the optional `overview` is kept apart because
/// the prompt layout puts it elsewhere).
#[derive(Debug, Clone, PartialEq)]
pub struct Prepared {
    pub tiles: Vec<Pixels>,
    pub overview: Option<Pixels>,
    pub grid_x: i32,
    pub grid_y: i32,
}

impl Prepared {
    pub fn tiled(&self) -> bool {
        (self.grid_x > 0 && self.grid_y > 0) || self.overview.is_some()
    }
}

/// Token budget overrides (0 = the model's own limits).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Limits {
    pub min_tokens: i32,
    pub max_tokens: i32,
}

impl Limits {
    pub const NONE: Limits = Limits { min_tokens: 0, max_tokens: 0 };
}

pub fn preprocess(m: &VisionParams, img: &Rgb, lim: Limits) -> Result<Prepared> {
    match m.projector {
        Projector::Idefics3 => idefics3(m, img, lim),
        Projector::Gemma3 => Ok(single(m, &fixed_size(m, img, Algo::Bilinear)?)),
        Projector::Qwen2vl | Projector::Qwen25vl | Projector::Qwen3vl => Ok(single(m, &dyn_size(m, img, lim)?)),
    }
}

fn single(m: &VisionParams, r: &Rgb) -> Prepared {
    Prepared { tiles: vec![normalize(m, r)], overview: None, grid_x: 0, grid_y: 0 }
}

/// Scales to [0, 1] and normalises with the file's mean and std (`float` arithmetic, as in Java).
pub fn normalize(m: &VisionParams, r: &Rgb) -> Pixels {
    let n = r.width * r.height;
    let mut out = vec![0f32; 3 * n];
    for i in 0..n {
        for c in 0..3 {
            let v = f32::from(r.data[3 * i + c]) / 255.0f32;
            out[3 * i + c] = (v - m.mean[c]) / m.std[c];
        }
    }
    Pixels { width: r.width, height: r.height, hwc: out }
}

// ------------------------------------------------------------------ fixed size (Gemma 3)

fn fixed_size(m: &VisionParams, img: &Rgb, algo: Algo) -> Result<Rgb> {
    let s = m.image_size;
    resize::resize(img, Size::new(s, s), algo, Pad::Ceil, Some([0, 0, 0]))
}

// ------------------------------------------------------------------ dynamic size (Qwen-VL)

/// The pixel limits of a dynamic-resolution encoder: its own token limits, or the caller's overrides.
pub fn pixel_limits(m: &VisionParams, def_min_tokens: i32, def_max_tokens: i32, lim: Limits) -> [i32; 2] {
    let area = m.patch_size.wrapping_mul(m.patch_size).wrapping_mul(m.n_merge).wrapping_mul(m.n_merge);
    let min_tok = if lim.min_tokens > 0 { lim.min_tokens } else { def_min_tokens };
    let max_tok = if lim.max_tokens > 0 { lim.max_tokens } else { def_max_tokens };
    [min_tok.wrapping_mul(area), max_tok.wrapping_mul(area)]
}

fn dyn_size(m: &VisionParams, img: &Rgb, lim: Limits) -> Result<Rgb> {
    let target = dyn_target(m, img.width as i32, img.height as i32, lim);
    resize::resize(img, target, Algo::Bicubic, Pad::Ceil, Some([0, 0, 0]))
}

/// The size `dyn_size` gives `(w, h)`: lets a caller count tokens without resizing.
pub fn dyn_target(m: &VisionParams, w: i32, h: i32, lim: Limits) -> Size {
    let px = pixel_limits(m, 8, 4096, lim);
    resize::calc_size_preserved_ratio(
        Size::new(w, h),
        SizeRule { align_size: m.patch_size.wrapping_mul(m.n_merge), min_pixels: px[0], max_pixels: px[1], longest_edge: 0 },
    )
}

// ------------------------------------------------------------------ idefics3 (SmolVLM)

fn idefics3(m: &VisionParams, img: &Rgb, lim: Limits) -> Result<Prepared> {
    let tile = m.image_size;
    let unit = m.patch_size.wrapping_mul(m.patch_size).wrapping_mul(m.n_merge).wrapping_mul(m.n_merge);
    let min_px = if lim.min_tokens > 0 { lim.min_tokens.wrapping_mul(unit) } else { -1 };
    let max_px = if lim.max_tokens > 0 { lim.max_tokens.wrapping_mul(unit) } else { -1 };
    let orig = Size::new(img.width as i32, img.height as i32);
    let mut slices: Vec<Rgb> = Vec::new();
    let overview;
    let (grid_x, grid_y);
    if m.image_longest_edge > 0 && min_px <= 0 && max_px <= 0 {
        // the processor's own recipe: longest side to the preprocessor size, then up to whole tiles, everything with
        // Lanczos and no padding
        let longest = m.image_longest_edge;
        let aspect = f64::from(orig.width) / f64::from(orig.height);
        let (mut rw, mut rh);
        if orig.width >= orig.height {
            rw = longest;
            rh = (f64::from(longest) / aspect) as i32;
            rh += rh % 2;
        } else {
            rh = longest;
            rw = (f64::from(longest) * aspect) as i32;
            rw += rw % 2;
        }
        grid_x = (rw + tile - 1) / tile;
        grid_y = (rh + tile - 1) / tile;
        let refined = Size::new(grid_x * tile, grid_y * tile);
        let resized = resize::resize(img, Size::new(rw, rh), Algo::Lanczos, Pad::None, None)?;
        let r = resize::resize(&resized, refined, Algo::Lanczos, Pad::None, None)?;
        overview = resize::resize(&r, Size::new(tile, tile), Algo::Lanczos, Pad::None, None)?;
        for y in 0..grid_y {
            for x in 0..grid_x {
                slices.push(resize::crop(&r, x * tile, y * tile, tile, tile)?);
            }
        }
    } else {
        // files without the preprocessor size (and token limits given by the caller): the generic llava-uhd slicing
        let refined = resize::calc_size_preserved_ratio(
            orig,
            SizeRule {
                align_size: tile,
                min_pixels: min_px.max(0),
                // (no budget given: at most 4 x 4 tiles)
                max_pixels: if max_px > 0 { max_px } else { 16i32.wrapping_mul(tile).wrapping_mul(tile) },
                longest_edge: m.image_longest_edge,
            },
        );
        grid_x = (refined.width + tile - 1) / tile;
        grid_y = (refined.height + tile - 1) / tile;
        let black = Some([0, 0, 0]);
        overview = resize::resize(img, Size::new(tile, tile), Algo::Bicubic, Pad::None, black)?;
        let r = resize::resize(img, refined, Algo::Bicubic, Pad::Ceil, black)?;
        let mut y = 0;
        while y < refined.height {
            let mut x = 0;
            while x < refined.width {
                slices.push(resize::crop(&r, x, y, tile.min(refined.width - x), tile.min(refined.height - y))?);
                x += tile;
            }
            y += tile;
        }
    }
    let tiles = slices.iter().map(|s| normalize(m, s)).collect();
    Ok(Prepared { tiles, overview: Some(normalize(m, &overview)), grid_x, grid_y })
}
