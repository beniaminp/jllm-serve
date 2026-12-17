//! Port of `vision/ImageDecoder.java`: the bytes of a picture file (PNG, JPEG, GIF, BMP) into [`Rgb`].
//!
//! The decoder reads the header first and refuses pictures over `max_pixels` before allocating anything, so a small
//! file that claims a huge canvas cannot exhaust memory. Alpha is dropped (like stb_image, which llama.cpp uses), a
//! gray picture is replicated to three channels, a 16-bit one is cut to its high byte, EXIF orientation is not
//! applied.
//!
//! Java used `ImageIO`; here `png`, `zune-jpeg`, `gif` and a small BMP reader do the work. Differences from ImageIO
//! that matter (measured, see docs chapter 12):
//!
//! * 16-bit colour PNG: Java's `getRGB` rounds `v * 255 / 65535`, which is up to 1 above the documented high byte;
//!   here it is the high byte (stb_image's `>> 8`, what the class comment says and what the gray path of the Java
//!   code does explicitly).
//! * Gray + alpha PNG: ImageIO gives a gray colour space picture and `getRGB` converts it (values change by up to
//!   73); here the gray is replicated, as the class comment says.
//! * JPEG: zune-jpeg and libjpeg use different IDCT and up-sampling code; pixels differ by a few levels.
//! * A header that claims a huge BMP is refused by the limit check here; ImageIO refuses it with its own message.

use super::bmp;
use super::rgb::Rgb;
use crate::javamath::io_err;
use jllm_base::{Error, Result};

/// Default limit on the decoded size of a source picture: 100 megapixels.
pub const MAX_PIXELS: i64 = 100_000_000;

/// Decodes with the default pixel limit.
pub fn decode(bytes: &[u8]) -> Result<Rgb> {
    decode_with_limit(bytes, MAX_PIXELS)
}

/// # Errors
/// If the bytes are not a picture, or it has more than `max_pixels` pixels.
pub fn decode_with_limit(bytes: &[u8], max_pixels: i64) -> Result<Rgb> {
    if bytes.is_empty() {
        return Err(io_err("the image is empty"));
    }
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        decode_png(bytes, max_pixels)
    } else if bytes.starts_with(&[0xFF, 0xD8]) {
        decode_jpeg(bytes, max_pixels)
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        decode_gif(bytes, max_pixels)
    } else if bytes.starts_with(b"BM") {
        bmp::decode(bytes, max_pixels)
    } else {
        Err(io_err("unrecognised image format (supported: PNG, JPEG, GIF, BMP)"))
    }
}

/// The size check every format runs on its header.
pub(crate) fn check_size(w: i64, h: i64, max_pixels: i64) -> Result<()> {
    if w <= 0 || h <= 0 || w.saturating_mul(h) > max_pixels {
        return Err(io_err(format!("the image is {w}x{h} pixels, more than the limit of {max_pixels}")));
    }
    Ok(())
}

fn cannot(e: impl std::fmt::Display) -> Error {
    io_err(format!("cannot decode the image: {e}"))
}

// ------------------------------------------------------------------ PNG

fn decode_png(bytes: &[u8], max_pixels: i64) -> Result<Rgb> {
    // the header guard reads IHDR itself: the decoder insists on image data before it reports the size
    if bytes.len() >= 24 && &bytes[12..16] == b"IHDR" {
        let w = i64::from(u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]));
        let h = i64::from(u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]));
        check_size(w, h, max_pixels)?;
    }
    let mut dec = png::Decoder::new(std::io::Cursor::new(bytes));
    // the decoder's default limit is 64 MiB of output; the pixel check below is the limit that matters
    dec.set_limits(png::Limits { bytes: usize::MAX });
    dec.set_transformations(png::Transformations::EXPAND);
    let mut reader = dec.read_info().map_err(cannot)?;
    let (w, h) = {
        let i = reader.info();
        (i64::from(i.width), i64::from(i.height))
    };
    check_size(w, h, max_pixels)?;
    let mut buf = vec![0u8; reader.output_buffer_size().ok_or_else(|| cannot("image too large"))?];
    let frame = reader.next_frame(&mut buf).map_err(cannot)?;
    let (ct, depth) = (frame.color_type, frame.bit_depth);
    let (w, h) = (frame.width as usize, frame.height as usize);
    let sixteen = depth == png::BitDepth::Sixteen;
    if !sixteen && depth != png::BitDepth::Eight {
        return Err(cannot("unexpected PNG bit depth after expansion"));
    }
    let step = if sixteen { 2 } else { 1 };
    let (ch, gray) = match ct {
        png::ColorType::Grayscale => (1, true),
        png::ColorType::GrayscaleAlpha => (2, true),
        png::ColorType::Rgb => (3, false),
        png::ColorType::Rgba => (4, false),
        png::ColorType::Indexed => return Err(cannot("unexpanded palette")),
    };
    let mut out = vec![0u8; 3 * w * h];
    let px = ch * step;
    // a 16-bit sample is stored big-endian: its first byte is the high byte
    for (i, src) in buf.chunks_exact(px).take(w * h).enumerate() {
        let o = 3 * i;
        if gray {
            out[o] = src[0];
            out[o + 1] = src[0];
            out[o + 2] = src[0];
        } else {
            out[o] = src[0];
            out[o + 1] = src[step];
            out[o + 2] = src[2 * step];
        }
    }
    Rgb::new(w, h, out)
}

// ------------------------------------------------------------------ JPEG

fn decode_jpeg(bytes: &[u8], max_pixels: i64) -> Result<Rgb> {
    use zune_jpeg::zune_core::bytestream::ZCursor;
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    use zune_jpeg::zune_core::options::DecoderOptions;
    // JPEG sides are at most 65535; the library's default cap (16384) would refuse legal pictures under 100 MP
    let opts = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB).set_max_width(65535).set_max_height(65535);
    let mut dec = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), opts);
    dec.decode_headers().map_err(cannot)?;
    let info = dec.info().ok_or_else(|| cannot("no JPEG header"))?;
    check_size(i64::from(info.width), i64::from(info.height), max_pixels)?;
    let out = dec.decode().map_err(cannot)?;
    Rgb::new(usize::from(info.width), usize::from(info.height), out)
}

// ------------------------------------------------------------------ GIF

fn decode_gif(bytes: &[u8], max_pixels: i64) -> Result<Rgb> {
    // the logical screen is in the header; checking it first refuses a canvas claim before any frame is parsed
    if bytes.len() >= 10 {
        let sw = i64::from(u16::from_le_bytes([bytes[6], bytes[7]]));
        let sh = i64::from(u16::from_le_bytes([bytes[8], bytes[9]]));
        check_size(sw, sh, max_pixels)?;
    }
    let mut opts = gif::DecodeOptions::new();
    opts.set_color_output(gif::ColorOutput::Indexed);
    let mut dec = opts.read_info(std::io::Cursor::new(bytes)).map_err(cannot)?;
    // the first frame, at the size of its own image descriptor (ImageIO returns the frame, not the logical screen)
    let (w, h) = {
        let f = dec.next_frame_info().map_err(cannot)?.ok_or_else(|| cannot("GIF without an image"))?;
        (i64::from(f.width), i64::from(f.height))
    };
    check_size(w, h, max_pixels)?;
    let (w, h) = (w as usize, h as usize);
    let mut buf = vec![0u8; w * h];
    dec.read_into_buffer(&mut buf).map_err(cannot)?;
    let pal: Vec<u8> = dec.palette().map_err(|_| cannot("GIF without a colour table"))?.to_vec();
    let mut out = vec![0u8; 3 * w * h];
    for (i, &ix) in buf.iter().enumerate() {
        let p = 3 * usize::from(ix);
        // an index past the table is black, as IndexColorModel gives; the transparent index keeps its colour
        if p + 3 <= pal.len() {
            out[3 * i..3 * i + 3].copy_from_slice(&pal[p..p + 3]);
        }
    }
    Rgb::new(w, h, out)
}

// ------------------------------------------------------------------ data: URLs

/// `data:image/png;base64,...`: the decoded bytes of a data URL.
///
/// The base64 decoder is `Base64.getMimeDecoder()`: characters outside the alphabet are skipped, padding is
/// optional, and the error texts are Java's. Without `;base64` the payload is percent-decoded as
/// `URLDecoder.decode(payload, ISO_8859_1)` does (`+` is a space).
pub fn data_url_bytes(url: &str) -> Result<Vec<u8>> {
    let comma = url.find(',');
    let comma = match comma {
        Some(c) if url.starts_with("data:") => c,
        _ => return Err(io_err("not a data URL")),
    };
    let meta = &url[5..comma];
    let payload = &url[comma + 1..];
    let r = if meta.ends_with(";base64") { mime_base64(payload) } else { url_decode_latin1(payload) };
    r.map_err(|e| io_err(format!("invalid base64 image data: {e}")))
}

/// `java.util.Base64.getMimeDecoder().decode(String)`.
pub(crate) fn mime_base64(s: &str) -> std::result::Result<Vec<u8>, String> {
    // String.getBytes(ISO_8859_1): characters above U+00FF become '?', which the MIME decoder skips
    let src: Vec<u8> = s.chars().map(|c| if (c as u32) < 256 { c as u32 as u8 } else { b'?' }).collect();
    let val = |b: u8| -> i32 {
        match b {
            b'A'..=b'Z' => i32::from(b - b'A'),
            b'a'..=b'z' => i32::from(b - b'a') + 26,
            b'0'..=b'9' => i32::from(b - b'0') + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => -2,
            _ => -1,
        }
    };
    let sl = src.len();
    let mut out = Vec::with_capacity(sl / 4 * 3 + 3);
    let (mut sp, mut shiftto, mut bits) = (0usize, 18i32, 0i32);
    while sp < sl {
        let b = val(src[sp]);
        sp += 1;
        if b < 0 {
            if b == -2 {
                // =  shiftto==18 unnecessary padding; x= shiftto==12 a dangling single x; xx= missing last =
                if shiftto == 6 && (sp == sl || {
                    let c = src[sp];
                    sp += 1;
                    c != b'='
                }) || shiftto == 18
                {
                    return Err("Input byte array has wrong 4-byte ending unit".into());
                }
                break;
            }
            continue; // MIME: skip what is not in the alphabet
        }
        bits |= b << shiftto;
        shiftto -= 6;
        if shiftto < 0 {
            out.push((bits >> 16) as u8);
            out.push((bits >> 8) as u8);
            out.push(bits as u8);
            shiftto = 18;
            bits = 0;
        }
    }
    // reached the end or hit padding '='
    match shiftto {
        6 => out.push((bits >> 16) as u8),
        0 => {
            out.push((bits >> 16) as u8);
            out.push((bits >> 8) as u8);
        }
        12 => return Err("Last unit does not have enough valid bits".into()),
        _ => {}
    }
    // anything left must be skippable
    while sp < sl {
        let b = val(src[sp]);
        sp += 1;
        if b < 0 && b != -2 {
            continue;
        }
        return Err(format!("Input byte array has incorrect ending byte at {sp}"));
    }
    Ok(out)
}

/// `URLDecoder.decode(s, ISO_8859_1)` followed by `getBytes(ISO_8859_1)`.
fn url_decode_latin1(s: &str) -> std::result::Result<Vec<u8>, String> {
    let chars: Vec<char> = s.chars().collect();
    let n = chars.len();
    let mut out = Vec::with_capacity(n);
    let mut i = 0;
    let push = |out: &mut Vec<u8>, c: char| out.push(if (c as u32) < 256 { c as u32 as u8 } else { b'?' });
    while i < n {
        match chars[i] {
            '+' => {
                out.push(b' ');
                i += 1;
            }
            '%' => {
                while i + 2 < n && chars[i] == '%' {
                    // Integer.parseInt(s, i + 1, i + 3, 16): an optional sign, then hex digits
                    let (c1, c2) = (chars[i + 1], chars[i + 2]);
                    let digit = |c: char| jllm_base::javafmt::digit16(c).map(|d| d as i32);
                    let v = if c1 == '+' || c1 == '-' {
                        let d = digit(c2).ok_or_else(|| nfe(c1, c2, 1))?;
                        if c1 == '-' { -d } else { d }
                    } else {
                        let a = digit(c1).ok_or_else(|| nfe(c1, c2, 0))?;
                        let b = digit(c2).ok_or_else(|| nfe(c1, c2, 1))?;
                        a * 16 + b
                    };
                    if v < 0 {
                        return Err("URLDecoder: Illegal hex characters in escape (%) pattern - negative value".into());
                    }
                    out.push(v as u8);
                    i += 3;
                    if i >= n {
                        break;
                    }
                }
                if i < n && chars[i] == '%' {
                    return Err("URLDecoder: Incomplete trailing escape (%) pattern".into());
                }
            }
            c => {
                push(&mut out, c);
                i += 1;
            }
        }
    }
    Ok(out)
}

fn nfe(c1: char, c2: char, at: usize) -> String {
    format!("URLDecoder: Illegal hex characters in escape (%) pattern - Error at index {at} in: \"{c1}{c2}\"")
}
