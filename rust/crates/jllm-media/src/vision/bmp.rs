//! A small BMP reader for [`super::image_decoder`]: what the JDK's BMP reader accepts and the pictures of the wild
//! use. 1, 4, 8-bit palettes (also RLE4 / RLE8), 16-bit (5-5-5, or bit fields), 24-bit, 32-bit (8-8-8 or bit
//! fields); the OS/2 12-byte header and the Windows 40 / 52 / 56 / 108 / 124-byte ones; bottom-up or top-down.
//! Alpha is dropped. Not read: embedded JPEG / PNG (compression 4, 5), the Windows CE alpha bit fields (6), OS/2
//! 64-byte headers with Huffman coding, 2-bit palettes.

use super::image_decoder::check_size;
use super::rgb::Rgb;
use crate::javamath::io_err;
use jllm_base::Result;

fn u16le(b: &[u8], p: usize) -> Result<u32> {
    b.get(p..p + 2).map(|s| u32::from(u16::from_le_bytes([s[0], s[1]]))).ok_or_else(|| io_err("cannot decode the image: truncated BMP header"))
}

fn u32le(b: &[u8], p: usize) -> Result<u32> {
    b.get(p..p + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]])).ok_or_else(|| io_err("cannot decode the image: truncated BMP header"))
}

/// A bit field mask: shift, and the float scale `DirectColorModel` uses to bring it to 8 bits.
struct Field {
    mask: u32,
    shift: u32,
    scale: f32,
}

impl Field {
    fn new(mask: u32) -> Field {
        let shift = if mask == 0 { 0 } else { mask.trailing_zeros() };
        let bits = (mask >> shift).count_ones();
        let scale = if bits == 0 { 1.0 } else { 255.0f32 / ((1u64 << bits) - 1) as f32 };
        Field { mask, shift, scale }
    }

    /// `(pixel & mask) >>> shift`, scaled like `DirectColorModel.getsRGBComponentFromsRGB`.
    fn get(&self, pixel: u32) -> u8 {
        let c = (pixel & self.mask) >> self.shift;
        if self.scale != 1.0 { (c as f32 * self.scale + 0.5f32) as i32 as u8 } else { c as u8 }
    }
}

pub(super) fn decode(b: &[u8], max_pixels: i64) -> Result<Rgb> {
    let bad = |m: &str| io_err(format!("cannot decode the image: {m}"));
    if b.len() < 26 {
        return Err(bad("truncated BMP header"));
    }
    let data_off = u32le(b, 10)? as usize;
    let hsize = u32le(b, 14)? as usize;
    let (w, h_raw, bits, comp, clr_used, planes);
    let core = hsize == 12;
    if core {
        w = i64::from(u16le(b, 18)?);
        h_raw = i64::from(u16le(b, 20)?);
        planes = u16le(b, 22)?;
        bits = u16le(b, 24)?;
        comp = 0;
        clr_used = 0;
    } else if hsize >= 40 {
        w = i64::from(u32le(b, 18)? as i32);
        h_raw = i64::from(u32le(b, 22)? as i32);
        planes = u16le(b, 26)?;
        bits = u16le(b, 28)?;
        comp = u32le(b, 30)?;
        clr_used = u32le(b, 46)? as usize;
    } else {
        return Err(bad("unsupported BMP header"));
    }
    let _ = planes;
    let top_down = h_raw < 0;
    let h = h_raw.abs();
    check_size(w, h, max_pixels)?;
    let (w, h) = (w as usize, h as usize);
    if !matches!(bits, 1 | 4 | 8 | 16 | 24 | 32) {
        return Err(bad(&format!("unsupported BMP bit depth {bits}")));
    }
    if !matches!(comp, 0..=3) {
        return Err(bad(&format!("unsupported BMP compression {comp}")));
    }
    if (comp == 1 && bits != 8) || (comp == 2 && bits != 4) || (comp == 3 && bits != 16 && bits != 32) {
        return Err(bad("BMP compression does not fit the bit depth"));
    }
    // colour masks
    let (mut mr, mut mg, mut mb) = if bits == 16 { (0x7C00u32, 0x03E0, 0x001F) } else { (0x00FF_0000, 0x0000_FF00, 0x0000_00FF) };
    let pal_start = 14 + hsize;
    if comp == 3 {
        // in a 52+ byte header the masks are its bytes 40..52; in a 40 byte one they follow it: the same offset
        let at = 14 + 40;
        mr = u32le(b, at)?;
        mg = u32le(b, at + 4)?;
        mb = u32le(b, at + 8)?;
    }
    // palette
    let mut palette: Vec<[u8; 3]> = Vec::new();
    if bits <= 8 {
        let n = if clr_used > 0 && clr_used <= 1 << bits { clr_used } else { 1usize << bits };
        let entry = if core { 3 } else { 4 };
        if pal_start + n * entry > b.len() {
            return Err(bad("truncated BMP palette"));
        }
        for i in 0..n {
            let p = pal_start + i * entry;
            palette.push([b[p + 2], b[p + 1], b[p]]);
        }
    }
    let data = b.get(data_off..).ok_or_else(|| bad("BMP pixel data offset is outside the file"))?;
    let mut out = vec![0u8; 3 * w * h];
    let put = |out: &mut [u8], y: usize, x: usize, rgb: [u8; 3]| {
        let row = if top_down { y } else { h - 1 - y };
        let o = 3 * (row * w + x);
        out[o..o + 3].copy_from_slice(&rgb);
    };
    let pal = |i: usize| -> [u8; 3] { palette.get(i).copied().unwrap_or([0, 0, 0]) };
    if comp == 1 || comp == 2 {
        let idx = rle(data, w, h, comp == 2).ok_or_else(|| bad("damaged RLE data"))?;
        for y in 0..h {
            for x in 0..w {
                put(&mut out, y, x, pal(usize::from(idx[y * w + x])));
            }
        }
        return Rgb::new(w, h, out);
    }
    let row_bytes = (w * usize::from(bits as u16)).div_ceil(32) * 4;
    if data.len() < row_bytes * (h - 1) + (w * bits as usize).div_ceil(8) {
        return Err(bad("truncated BMP pixel data"));
    }
    let (fr, fg, fb) = (Field::new(mr), Field::new(mg), Field::new(mb));
    for y in 0..h {
        let row = &data[y * row_bytes..];
        for x in 0..w {
            let rgb = match bits {
                1 => pal(usize::from((row[x / 8] >> (7 - (x & 7))) & 1)),
                4 => pal(usize::from(if x & 1 == 0 { row[x / 2] >> 4 } else { row[x / 2] & 15 })),
                8 => pal(usize::from(row[x])),
                16 => {
                    let v = u32::from(u16::from_le_bytes([row[2 * x], row[2 * x + 1]]));
                    [fr.get(v), fg.get(v), fb.get(v)]
                }
                24 => [row[3 * x + 2], row[3 * x + 1], row[3 * x]],
                _ => {
                    if comp == 3 {
                        let v = u32::from_le_bytes([row[4 * x], row[4 * x + 1], row[4 * x + 2], row[4 * x + 3]]);
                        [fr.get(v), fg.get(v), fb.get(v)]
                    } else {
                        [row[4 * x + 2], row[4 * x + 1], row[4 * x]]
                    }
                }
            };
            put(&mut out, y, x, rgb);
        }
    }
    Rgb::new(w, h, out)
}

/// RLE8 / RLE4 into a palette index per pixel, rows bottom-up (row 0 is the bottom row). Pixels the data never
/// reaches stay 0.
fn rle(d: &[u8], w: usize, h: usize, four: bool) -> Option<Vec<u8>> {
    let mut idx = vec![0u8; w * h];
    let (mut x, mut y) = (0usize, 0usize);
    let mut i = 0;
    let mut set = |x: usize, y: usize, v: u8| {
        if x < w && y < h {
            idx[y * w + x] = v;
        }
    };
    while i + 1 < d.len() {
        let (n, v) = (usize::from(d[i]), d[i + 1]);
        i += 2;
        if n > 0 {
            for k in 0..n {
                let val = if four { if k & 1 == 0 { v >> 4 } else { v & 15 } } else { v };
                set(x + k, y, val);
            }
            x += n;
            continue;
        }
        match v {
            0 => {
                x = 0;
                y += 1;
            }
            1 => break,
            2 => {
                x += usize::from(*d.get(i)?);
                y += usize::from(*d.get(i + 1)?);
                i += 2;
            }
            cnt => {
                let cnt = usize::from(cnt);
                let nbytes = if four { cnt.div_ceil(2) } else { cnt };
                let src = d.get(i..i + nbytes)?;
                for k in 0..cnt {
                    let val = if four { if k & 1 == 0 { src[k / 2] >> 4 } else { src[k / 2] & 15 } } else { src[k] };
                    set(x + k, y, val);
                }
                x += cnt;
                i += nbytes + (nbytes & 1);
            }
        }
    }
    Some(idx)
}
