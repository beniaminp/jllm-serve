//! Port of `diffusion/Imaging.java`: the picture type the diffusion stack passes around, PNG / JPEG decoding and
//! PNG / JPEG encoding (Java's ImageIO), the separable Catmull–Rom resampler of the img2img / mask paths, area
//! averaging of masks and the -1..1 pixel conversions of the VAE.
//!
//! `decode` composites transparency over white exactly as Java does (`(c·a + 255·(255−a) + 127) / 255`);
//! `decodeMask` reads alpha when the picture has any (transparent = repaint), else luminance. JPEG decoding uses
//! `zune-jpeg` (the V1 front end's decoder), so pixels can differ from libjpeg by a few levels; PNG output is a
//! valid standard PNG whose bytes need not equal ImageIO's (the tests compare decoded pixels; WebP is the format
//! whose bytes are required to match Java).

#![forbid(unsafe_code)]

use std::io::Cursor;

use jllm_base::{Error, Result};

use crate::javamath::{io_err, round_f32};
use crate::vision::image_decoder::{MAX_PIXELS, check_size, decode as decode_rgb};

/// An 8-bit RGB image, `rgb[(y·width + x)·3 + c]` (Java `Imaging.Image`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

impl Image {
    /// # Errors
    /// If `rgb` is not `width · height · 3` bytes (`IllegalArgumentException` in Java).
    pub fn new(width: usize, height: usize, rgb: Vec<u8>) -> Result<Image> {
        let want = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3));
        if want != Some(rgb.len()) {
            return Err(Error::invalid(format!(
                "rgb has {} bytes for {width}x{height}",
                rgb.len()
            )));
        }
        Ok(Image { width, height, rgb })
    }
}

// ------------------------------------------------------------------ decoding

fn decode_argb(data: &[u8]) -> Result<(usize, usize, Vec<u32>)> {
    if data.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        decode_png_argb(data)
    } else if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
        decode_gif_argb(data)
    } else if data.starts_with(&[0xFF, 0xD8]) || data.starts_with(b"BM") {
        let rgb = decode_rgb(data)?;
        let mut px = Vec::with_capacity(rgb.width * rgb.height);
        for c in rgb.data.chunks_exact(3) {
            px.push(0xFF00_0000 | (u32::from(c[0]) << 16) | (u32::from(c[1]) << 8) | u32::from(c[2]));
        }
        Ok((rgb.width, rgb.height, px))
    } else {
        Err(io_err("not a supported image (PNG, JPEG, GIF or BMP expected)"))
    }
}

fn decode_png_argb(bytes: &[u8]) -> Result<(usize, usize, Vec<u32>)> {
    let cannot = |e: &dyn std::fmt::Display| io_err(format!("cannot decode the image: {e}"));
    if bytes.len() >= 24 && &bytes[12..16] == b"IHDR" {
        let w = i64::from(u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]));
        let h = i64::from(u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]));
        check_size(w, h, MAX_PIXELS)?;
    }
    let mut dec = png::Decoder::new(Cursor::new(bytes));
    dec.set_limits(png::Limits { bytes: usize::MAX });
    dec.set_transformations(png::Transformations::EXPAND);
    let mut reader = dec.read_info().map_err(|e| cannot(&e))?;
    let (w, h) = {
        let i = reader.info();
        (i64::from(i.width), i64::from(i.height))
    };
    check_size(w, h, MAX_PIXELS)?;
    let mut buf = vec![0u8; reader.output_buffer_size().ok_or_else(|| cannot(&"image too large"))?];
    let frame = reader.next_frame(&mut buf).map_err(|e| cannot(&e))?;
    let (w, h) = (frame.width as usize, frame.height as usize);
    let depth = frame.bit_depth;
    let step = if depth == png::BitDepth::Sixteen { 2 } else { 1 };
    if depth != png::BitDepth::Eight && depth != png::BitDepth::Sixteen {
        return Err(cannot(&"unexpected PNG bit depth after expansion"));
    }
    let sample8 = |src: &[u8], index: usize| -> u8 {
        if step == 2 {
            let v = u16::from_be_bytes([src[index * 2], src[index * 2 + 1]]);
            ((u32::from(v) * 255 + 32767) / 65535) as u8
        } else {
            src[index]
        }
    };
    let mut px = Vec::with_capacity(w * h);
    match frame.color_type {
        png::ColorType::Grayscale => {
            for i in 0..w * h {
                let g = sample8(&buf, i);
                px.push(0xFF00_0000 | (u32::from(g) << 16) | (u32::from(g) << 8) | u32::from(g));
            }
        }
        png::ColorType::GrayscaleAlpha => {
            for i in 0..w * h {
                let g = sample8(&buf, 2 * i);
                let a = sample8(&buf, 2 * i + 1);
                px.push((u32::from(a) << 24) | (u32::from(g) << 16) | (u32::from(g) << 8) | u32::from(g));
            }
        }
        png::ColorType::Rgb => {
            for i in 0..w * h {
                let r = sample8(&buf, 3 * i);
                let g = sample8(&buf, 3 * i + 1);
                let b = sample8(&buf, 3 * i + 2);
                px.push(0xFF00_0000 | (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b));
            }
        }
        png::ColorType::Rgba => {
            for i in 0..w * h {
                let r = sample8(&buf, 4 * i);
                let g = sample8(&buf, 4 * i + 1);
                let b = sample8(&buf, 4 * i + 2);
                let a = sample8(&buf, 4 * i + 3);
                px.push((u32::from(a) << 24) | (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b));
            }
        }
        png::ColorType::Indexed => return Err(cannot(&"unexpanded palette")),
    }
    Ok((w, h, px))
}

fn decode_gif_argb(bytes: &[u8]) -> Result<(usize, usize, Vec<u32>)> {
    let cannot = |e: &dyn std::fmt::Display| io_err(format!("cannot decode the image: {e}"));
    if bytes.len() >= 10 {
        let sw = i64::from(u16::from_le_bytes([bytes[6], bytes[7]]));
        let sh = i64::from(u16::from_le_bytes([bytes[8], bytes[9]]));
        check_size(sw, sh, MAX_PIXELS)?;
    }
    let mut opts = gif::DecodeOptions::new();
    opts.set_color_output(gif::ColorOutput::RGBA);
    let mut dec = opts.read_info(Cursor::new(bytes)).map_err(|e| cannot(&e))?;
    let (w, h) = {
        let f = dec
            .next_frame_info()
            .map_err(|e| cannot(&e))?
            .ok_or_else(|| cannot(&"GIF without an image"))?;
        (usize::from(f.width), usize::from(f.height))
    };
    check_size(w as i64, h as i64, MAX_PIXELS)?;
    let mut buf = vec![0u8; w * h * 4];
    dec.read_into_buffer(&mut buf).map_err(|e| cannot(&e))?;
    let mut px = Vec::with_capacity(w * h);
    for c in buf.chunks_exact(4) {
        px.push((u32::from(c[3]) << 24) | (u32::from(c[0]) << 16) | (u32::from(c[1]) << 8) | u32::from(c[2]));
    }
    Ok((w, h, px))
}

/// Decodes a PNG / JPEG / GIF / BMP; transparent pixels are composited over white.
pub fn decode(data: &[u8]) -> Result<Image> {
    let (w, h, px) = decode_argb(data)?;
    let mut rgb = Vec::with_capacity(w * h * 3);
    for p in px {
        let a = ((p >> 24) & 255) as i32;
        let mut r = ((p >> 16) & 255) as i32;
        let mut g = ((p >> 8) & 255) as i32;
        let mut b = (p & 255) as i32;
        if a < 255 {
            r = (r * a + 255 * (255 - a) + 127) / 255;
            g = (g * a + 255 * (255 - a) + 127) / 255;
            b = (b * a + 255 * (255 - a) + 127) / 255;
        }
        rgb.push(r as u8);
        rgb.push(g as u8);
        rgb.push(b as u8);
    }
    Image::new(w, h, rgb)
}

/// Decodes an inpainting mask to values in 0..1 where 1 means "repaint here". A picture with transparent pixels is
/// read as OpenAI's edit masks are (transparent = repaint); otherwise white = repaint, black = keep.
/// Returns the mask (`width · height` values in row order) and the picture's size.
pub fn decode_mask(data: &[u8]) -> Result<(Vec<f32>, usize, usize)> {
    let (w, h, px) = decode_argb(data)?;
    let has_alpha = px.iter().any(|p| (p >> 24) < 255);
    let mut m = Vec::with_capacity(w * h);
    for p in px {
        if has_alpha {
            m.push(1f32 - ((p >> 24) as f32) / 255f32);
        } else {
            let r = ((p >> 16) & 255) as f32;
            let g = ((p >> 8) & 255) as f32;
            let b = (p & 255) as f32;
            m.push((r * 0.299f32 + g * 0.587f32 + b * 0.114f32) / 255f32);
        }
    }
    Ok((m, w, h))
}

// ------------------------------------------------------------------ encoding

/// Encodes as PNG (RGB, 8-bit). The bytes are a valid PNG; ImageIO's deflate stream is not reproduced.
pub fn png(img: &Image) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, img.width as u32, img.height as u32);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().expect("PNG header");
        writer.write_image_data(&img.rgb).expect("PNG pixels");
    }
    out
}

/// A JPEG of the picture at the given quality (0..1).
pub fn jpeg(img: &Image, quality: f32) -> Result<Vec<u8>> {
    let q = (quality * 100f32).round().clamp(1.0, 100.0) as u8;
    let mut out = Vec::new();
    let enc = jpeg_encoder::Encoder::new(&mut out, q);
    enc.encode(
        &img.rgb,
        u16::try_from(img.width).map_err(|_| io_err("JPEG width too large"))?,
        u16::try_from(img.height).map_err(|_| io_err("JPEG height too large"))?,
        jpeg_encoder::ColorType::Rgb,
    )
    .map_err(|e| io_err(format!("JPEG encode: {e}")))?;
    Ok(out)
}

// ------------------------------------------------------------------ resampling

/// Resamples `src` (interleaved, `ch` values per pixel) to `dw × dh` with a bicubic (Catmull–Rom) kernel; when
/// shrinking, the kernel is widened by the scale so that every source pixel counts (no aliasing).
pub fn resize(src: &[f32], sw: usize, sh: usize, ch: usize, dw: usize, dh: usize) -> Result<Vec<f32>> {
    let want = |w: usize, h: usize, c: usize| w.checked_mul(h).and_then(|n| n.checked_mul(c));
    if want(sw, sh, ch) != Some(src.len()) {
        return Err(Error::invalid(format!(
            "source is {} values, not {sw}x{sh}x{ch}",
            src.len()
        )));
    }
    if sw == dw && sh == dh {
        return Ok(src.to_vec());
    }
    if dw == 0 || dh == 0 || sh == 0 {
        return Ok(Vec::new());
    }
    let tmp = resize_axis(src, sw, sh, ch, dw, true)?;
    resize_axis(&tmp, dw, sh, ch, dh, false)
}

fn resize_axis(src: &[f32], w: usize, h: usize, ch: usize, new_size: usize, horizontal: bool) -> Result<Vec<f32>> {
    let old_size = if horizontal { w } else { h };
    if new_size == 0 || old_size == 0 {
        return Ok(Vec::new());
    }
    let scale = old_size as f64 / new_size as f64;
    let filter_scale = scale.max(1.0);
    let support = 2.0 * filter_scale;
    let out_w = if horizontal { new_size } else { w };
    let out_h = if horizontal { h } else { new_size };
    let mut out = vec![0f32; out_w * out_h * ch];
    for o in 0..new_size {
        let center = (o as f64 + 0.5) * scale;
        let lo = 0f64.max((center - support).floor()) as usize;
        let hi = (old_size as f64).min((center + support).ceil()) as usize;
        let mut wt = vec![0f64; hi.saturating_sub(lo)];
        let mut sum = 0f64;
        for i in lo..hi {
            let wv = cubic((i as f64 + 0.5 - center) / filter_scale);
            wt[i - lo] = wv;
            sum += wv;
        }
        for v in &mut wt {
            *v /= sum;
        }
        if horizontal {
            for y in 0..h {
                for c in 0..ch {
                    let mut acc = 0f64;
                    for i in lo..hi {
                        acc += wt[i - lo] * f64::from(src[(y * w + i) * ch + c]);
                    }
                    out[(y * out_w + o) * ch + c] = acc as f32;
                }
            }
        } else {
            for x in 0..w {
                for c in 0..ch {
                    let mut acc = 0f64;
                    for i in lo..hi {
                        acc += wt[i - lo] * f64::from(src[(i * w + x) * ch + c]);
                    }
                    out[(o * out_w + x) * ch + c] = acc as f32;
                }
            }
        }
    }
    Ok(out)
}

/// Catmull–Rom kernel (a = −0.5).
fn cubic(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        1.5 * x * x * x - 2.5 * x * x + 1.0
    } else if x < 2.0 {
        -0.5 * x * x * x + 2.5 * x * x - 4.0 * x + 2.0
    } else {
        0.0
    }
}

/// Area-average downsampling of a one-channel map by integer-ish factors (used for latent-size masks).
pub fn area_resize(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Result<Vec<f32>> {
    if sw.checked_mul(sh) != Some(src.len()) {
        return Err(Error::invalid(format!(
            "source is {} values, not {sw}x{sh}",
            src.len()
        )));
    }
    let mut out = vec![0f32; dw * dh];
    for y in 0..dh {
        let y0 = (y as i64 * sh as i64 / dh as i64) as usize;
        let y1 = (y0 + 1).max(((y + 1) as i64 * sh as i64 / dh as i64) as usize);
        for x in 0..dw {
            let x0 = (x as i64 * sw as i64 / dw as i64) as usize;
            let x1 = (x0 + 1).max(((x + 1) as i64 * sw as i64 / dw as i64) as usize);
            let mut acc = 0f64;
            for yy in y0..y1 {
                for xx in x0..x1 {
                    acc += f64::from(src[yy * sw + xx]);
                }
            }
            out[y * dw + x] = (acc / ((y1 - y0) * (x1 - x0)) as f64) as f32;
        }
    }
    Ok(out)
}

/// RGB bytes to floats in -1..1 (the VAE's input range).
pub fn to_unit(img: &Image) -> Vec<f32> {
    img.rgb.iter().map(|&v| v as f32 / 127.5f32 - 1f32).collect()
}

/// Floats in -1..1 (roughly) to RGB bytes, clamped.
pub fn from_unit(f: &[f32], w: usize, h: usize) -> Result<Image> {
    let n = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| Error::invalid(format!("image size overflows: {w}x{h}")))?;
    if f.len() < n {
        return Err(Error::invalid(format!(
            "fromUnit needs {n} values for {w}x{h}, got {}",
            f.len()
        )));
    }
    let mut rgb = Vec::with_capacity(n);
    for &x in &f[..n] {
        let v = x / 2f32 + 0.5f32;
        let r = round_f32(v * 255f32).clamp(0, 255) as u8;
        rgb.push(r);
    }
    Image::new(w, h, rgb)
}

/// Resizes an RGB image (bicubic, antialiased).
pub fn resize_image(img: &Image, w: usize, h: usize) -> Result<Image> {
    if img.width == w && img.height == h {
        return Ok(img.clone());
    }
    let f: Vec<f32> = img.rgb.iter().map(|&b| f32::from(b)).collect();
    let r = resize(&f, img.width, img.height, 3, w, h)?;
    let mut out = Vec::with_capacity(w * h * 3);
    for &x in &r {
        out.push(round_f32(x).clamp(0, 255) as u8);
    }
    Image::new(w, h, out)
}
