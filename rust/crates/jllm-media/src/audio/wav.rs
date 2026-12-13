//! Port of `audio/Wav.java`: audio files in pure Rust.
//!
//! Reads RIFF/WAVE (PCM 8/16/24/32-bit, IEEE float 32/64, A-law and mu-law, `WAVE_FORMAT_EXTENSIBLE` wrapping any of
//! these), AIFF / AIFF-C (PCM 8..32-bit, "sowt" little-endian and "fl32"/"fl64" float) and Sun/NeXT `.au` (PCM,
//! float, mu-law, A-law), and writes 16-bit or 32-bit float PCM WAV. Other containers are handed to ffmpeg by
//! [`super::AudioDecoder`].
//!
//! Where the Java code would throw an `IndexOutOfBoundsException` / `NegativeArraySizeException` /
//! `ArithmeticException` on a damaged header (a runtime failure, not the `IOException` the callers expect), this
//! port returns the same kind of error as for the other damaged files: an `IOException`-style [`jllm_base::Error`].

use crate::javamath::{io_err, max_f32, min_f32, round_f32, round_f64, scalb};
use jllm_base::Result;
use std::borrow::Cow;

/// Decoded audio: one array of samples in [-1, 1] per channel (equal lengths) and the sample rate.
#[derive(Debug, Clone, PartialEq)]
pub struct Audio {
    pub channels: Vec<Vec<f32>>,
    pub sample_rate: i32,
}

impl Audio {
    /// Samples per channel.
    pub fn length(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }

    /// Duration in seconds (0 for a zero sample rate).
    pub fn seconds(&self) -> f64 {
        if self.sample_rate == 0 { 0.0 } else { self.length() as f64 / f64::from(self.sample_rate) }
    }

    /// The mean of the channels (the single channel itself, without a copy, for mono).
    pub fn mono(&self) -> Cow<'_, [f32]> {
        if self.channels.len() == 1 {
            return Cow::Borrowed(&self.channels[0]);
        }
        let n = self.length();
        let mut out = vec![0f32; n];
        for c in &self.channels {
            for i in 0..n {
                out[i] += c[i];
            }
        }
        let k = 1f32 / self.channels.len() as f32;
        for v in &mut out {
            *v *= k;
        }
        Cow::Owned(out)
    }
}

/// True when `b` starts like a file this module reads (RIFF/WAVE, FORM/AIFF, .snd).
pub fn recognizes(b: &[u8]) -> bool {
    if b.len() < 12 {
        return false;
    }
    let a = &b[0..4];
    let c = &b[8..12];
    (a == b"RIFF" && c == b"WAVE") || (a == b"FORM" && (c == b"AIFF" || c == b"AIFC")) || a == b".snd"
}

/// Reads a WAV, AIFF or AU file.
pub fn read(file: &[u8]) -> Result<Audio> {
    if file.len() < 12 {
        return Err(io_err(format!("not an audio file: only {} bytes", file.len())));
    }
    match &file[0..4] {
        b"RIFF" | b"RF64" => read_wave(file),
        b"FORM" => read_aiff(file),
        b".snd" => read_au(file),
        _ => Err(io_err("unsupported audio container (expected WAV, AIFF or AU)")),
    }
}

// ------------------------------------------------------------------ byte access

#[derive(Clone, Copy, PartialEq, Eq)]
enum Order {
    Little,
    Big,
}

fn u16_at(b: &[u8], p: usize, o: Order) -> Result<u16> {
    let s: [u8; 2] = b.get(p..p + 2).and_then(|s| s.try_into().ok()).ok_or_else(|| io_err("truncated audio header"))?;
    Ok(if o == Order::Little { u16::from_le_bytes(s) } else { u16::from_be_bytes(s) })
}

fn i32_at(b: &[u8], p: usize, o: Order) -> Result<i32> {
    let s: [u8; 4] = b.get(p..p + 4).and_then(|s| s.try_into().ok()).ok_or_else(|| io_err("truncated audio header"))?;
    Ok(if o == Order::Little { i32::from_le_bytes(s) } else { i32::from_be_bytes(s) })
}

fn id_at(b: &[u8], p: usize) -> &[u8] {
    &b[p..p + 4]
}

// ------------------------------------------------------------------ WAVE

fn read_wave(file: &[u8]) -> Result<Audio> {
    if &file[8..12] != b"WAVE" {
        return Err(io_err("not a WAVE file"));
    }
    let le = Order::Little;
    let len = file.len() as u64;
    let mut pos: u64 = 12;
    let (mut format, mut channels, mut rate, mut bits) = (0i32, 0i32, 0i32, 0i32);
    let mut have_fmt = false;
    while pos + 8 <= len {
        let p = pos as usize;
        let id = id_at(file, p);
        let size = u64::from(i32_at(file, p + 4, le)? as u32);
        let body = pos + 8;
        if id == b"fmt " {
            if size < 16 || body + 16 > len {
                return Err(io_err("truncated WAVE fmt chunk"));
            }
            let b = body as usize;
            format = i32::from(u16_at(file, b, le)?);
            channels = i32::from(u16_at(file, b + 2, le)?);
            rate = i32_at(file, b + 4, le)?;
            bits = i32::from(u16_at(file, b + 14, le)?);
            // WAVE_FORMAT_EXTENSIBLE: the real format is the first 2 bytes of the sub-format GUID
            if format == 0xFFFE && size >= 26 {
                format = i32::from(u16_at(file, b + 24, le)?);
            }
            have_fmt = true;
        } else if id == b"data" {
            if !have_fmt {
                return Err(io_err("WAVE data chunk before its fmt chunk"));
            }
            let avail = len - body;
            // a streamed file (size 0 or 0xFFFFFFFF) or a truncated one: use what is there
            let n = if size == 0 || size == 0xFFFF_FFFF || size > avail { avail } else { size };
            return decode_pcm(file, body as usize, n as usize, format, channels, rate, bits, le);
        }
        let next = body + size + (size & 1);
        if next > len {
            break;
        }
        pos = next;
    }
    Err(io_err("WAVE file without a data chunk"))
}

#[allow(clippy::too_many_arguments)]
fn decode_pcm(f: &[u8], off: usize, len: usize, format: i32, channels: i32, rate: i32, bits: i32, order: Order) -> Result<Audio> {
    if !(1..=65535).contains(&channels) || rate < 1 {
        return Err(io_err(format!("invalid audio format: {channels} channels at {rate} Hz")));
    }
    let bytes = if format == 6 || format == 7 { 1 } else { (bits + 7) / 8 };
    if !(1..=8).contains(&bytes) {
        return Err(io_err(format!("unsupported sample size: {bits} bits")));
    }
    let (bytes, ch) = (bytes as usize, channels as usize);
    let frames = len / (bytes * ch);
    let mut out = vec![vec![0f32; frames]; ch];
    if frames == 0 {
        return Ok(Audio { channels: out, sample_rate: rate });
    }
    // Java reads the first sample before it notices an unsupported format, so an empty data chunk is never an error
    let decode = sample_decoder(format, bytes, order)?;
    let mut p = off;
    for i in 0..frames {
        for c in out.iter_mut() {
            c[i] = decode(&f[p..p + bytes]);
            p += bytes;
        }
    }
    Ok(Audio { channels: out, sample_rate: rate })
}

type SampleFn = Box<dyn Fn(&[u8]) -> f32>;

fn sample_decoder(format: i32, bytes: usize, order: Order) -> Result<SampleFn> {
    let le = order == Order::Little;
    Ok(match format {
        1 => match bytes {
            1 => Box::new(|b| (f32::from(b[0]) - 128.0) / 128.0),
            2 => Box::new(move |b| {
                let v = if le { i16::from_le_bytes([b[0], b[1]]) } else { i16::from_be_bytes([b[0], b[1]]) };
                f32::from(v) / 32768.0
            }),
            3 => Box::new(move |b| {
                let v = if le {
                    i32::from(b[0]) | (i32::from(b[1]) << 8) | (i32::from(b[2] as i8) << 16)
                } else {
                    i32::from(b[2]) | (i32::from(b[1]) << 8) | (i32::from(b[0] as i8) << 16)
                };
                v as f32 / 8388608.0
            }),
            4 => Box::new(move |b| {
                let a = [b[0], b[1], b[2], b[3]];
                let v = if le { i32::from_le_bytes(a) } else { i32::from_be_bytes(a) };
                v as f32 / 2147483648.0
            }),
            _ => return Err(io_err(format!("unsupported PCM sample size: {} bits", bytes * 8))),
        },
        3 => match bytes {
            4 => Box::new(move |b| {
                let a = [b[0], b[1], b[2], b[3]];
                if le { f32::from_le_bytes(a) } else { f32::from_be_bytes(a) }
            }),
            8 => Box::new(move |b| {
                let a = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
                (if le { f64::from_le_bytes(a) } else { f64::from_be_bytes(a) }) as f32
            }),
            _ => return Err(io_err(format!("unsupported float sample size: {} bits", bytes * 8))),
        },
        6 => Box::new(|b| alaw(i32::from(b[0])) as f32 / 32768.0),
        7 => Box::new(|b| mulaw(i32::from(b[0])) as f32 / 32768.0),
        _ => {
            return Err(io_err(format!(
                "unsupported WAVE format tag {format} (PCM, float, A-law and mu-law are read; convert other encodings to WAV)"
            )));
        }
    })
}

fn mulaw(u: i32) -> i32 {
    let u = !u & 0xFF;
    let mut t = ((u & 0x0F) << 3) + 0x84;
    t <<= (u & 0x70) >> 4;
    if u & 0x80 != 0 { 0x84 - t } else { t - 0x84 }
}

fn alaw(a: i32) -> i32 {
    let a = a ^ 0x55;
    let t = (a & 0x0F) << 4;
    let seg = (a & 0x70) >> 4;
    let t = match seg {
        0 => t + 8,
        1 => t + 0x108,
        _ => (t + 0x108) << (seg - 1),
    };
    if a & 0x80 != 0 { t } else { -t }
}

// ------------------------------------------------------------------ AIFF

fn read_aiff(file: &[u8]) -> Result<Audio> {
    let be = Order::Big;
    let aifc = &file[8..12] == b"AIFC";
    let len = file.len() as u64;
    let mut pos: u64 = 12;
    let (mut channels, mut bits, mut rate) = (0i32, 0i32, 0i32);
    let mut comp: &[u8] = b"NONE";
    while pos + 8 <= len {
        let p = pos as usize;
        let id = id_at(file, p);
        let size = u64::from(i32_at(file, p + 4, be)? as u32);
        let body = pos + 8;
        if id == b"COMM" {
            if body + 18 > len {
                return Err(io_err("truncated AIFF COMM chunk"));
            }
            let b = body as usize;
            channels = i32::from(u16_at(file, b, be)?);
            bits = i32::from(u16_at(file, b + 6, be)?);
            rate = round_f64(extended(file, b + 8)) as i32;
            if aifc && size >= 22 {
                comp = file.get(b + 18..b + 22).ok_or_else(|| io_err("truncated AIFF COMM chunk"))?;
            }
        } else if id == b"SSND" {
            if body + 8 > len {
                return Err(io_err("truncated AIFF SSND chunk"));
            }
            let b = body as usize;
            let offset = i64::from(i32_at(file, b, be)?);
            let start = body as i64 + 8 + offset;
            if start < 0 || start as u64 > len {
                return Err(io_err("invalid AIFF sound data offset"));
            }
            let avail = len as i64 - start;
            let n = (size as i64 - 8 - offset).max(0).min(avail) as usize;
            let start = start as usize;
            let little = comp == b"sowt";
            let flt = matches!(comp, b"fl32" | b"FL32" | b"fl64" | b"FL64");
            if comp != b"NONE" && comp != b"twos" && !little && !flt && comp != b"in24" && comp != b"in32" {
                return Err(io_err(format!("unsupported AIFF-C compression '{}'", latin1(comp))));
            }
            let order = if little { Order::Little } else { Order::Big };
            let bytes = (bits + 7) / 8;
            if !flt && bytes == 1 {
                // AIFF 8-bit PCM is signed, unlike WAVE's unsigned
                if !(1..=65535).contains(&channels) {
                    return Err(io_err(format!("invalid audio format: {channels} channels at {rate} Hz")));
                }
                return Ok(signed8(file, start, n, channels as usize, rate));
            }
            return decode_pcm(file, start, n, if flt { 3 } else { 1 }, channels, rate, bits, order);
        }
        let next = body + size + (size & 1);
        if next > len {
            break;
        }
        pos = next;
    }
    Err(io_err("AIFF file without a sound chunk"))
}

fn latin1(b: &[u8]) -> String {
    b.iter().map(|&c| c as char).collect()
}

/// An 80-bit IEEE extended float (the AIFF sample rate).
fn extended(f: &[u8], p: usize) -> f64 {
    let se = (i32::from(f[p]) << 8) | i32::from(f[p + 1]);
    let mut mant: u64 = 0;
    for i in 0..8 {
        mant = (mant << 8) | u64::from(f[p + 2 + i]);
    }
    let exp = se & 0x7FFF;
    let m = mant >> 11;
    let v = if m == 0 && exp == 0 { 0.0 } else { scalb(m as f64, exp - 16383 - 52) };
    if se & 0x8000 != 0 { -v } else { v }
}

// ------------------------------------------------------------------ AU

fn read_au(file: &[u8]) -> Result<Audio> {
    let be = Order::Big;
    if file.len() < 24 {
        return Err(io_err("truncated AU header"));
    }
    let off = i64::from(i32_at(file, 4, be)?);
    let size = i64::from(i32_at(file, 8, be)? as u32);
    let enc = i32_at(file, 12, be)?;
    let rate = i32_at(file, 16, be)?;
    let channels = i32_at(file, 20, be)?;
    if off < 0 || off > file.len() as i64 {
        return Err(io_err("invalid AU data offset"));
    }
    let avail = file.len() as i64 - off;
    let n = (if size == 0xFFFF_FFFF || size > avail { avail } else { size }) as usize;
    let off = off as usize;
    match enc {
        1 => decode_pcm(file, off, n, 7, channels, rate, 8, be),
        2 => {
            if !(1..=65535).contains(&channels) {
                return Err(io_err(format!("invalid audio format: {channels} channels at {rate} Hz")));
            }
            Ok(signed8(file, off, n, channels as usize, rate))
        }
        3 => decode_pcm(file, off, n, 1, channels, rate, 16, be),
        4 => decode_pcm(file, off, n, 1, channels, rate, 24, be),
        5 => decode_pcm(file, off, n, 1, channels, rate, 32, be),
        6 => decode_pcm(file, off, n, 3, channels, rate, 32, be),
        7 => decode_pcm(file, off, n, 3, channels, rate, 64, be),
        27 => decode_pcm(file, off, n, 6, channels, rate, 8, be),
        _ => Err(io_err(format!("unsupported AU encoding {enc}"))),
    }
}

fn signed8(f: &[u8], off: usize, len: usize, channels: usize, rate: i32) -> Audio {
    let frames = len / channels;
    let mut out = vec![vec![0f32; frames]; channels];
    for i in 0..frames {
        for (c, ch) in out.iter_mut().enumerate() {
            ch[i] = f32::from(f[off + i * channels + c] as i8) / 128.0;
        }
    }
    Audio { channels: out, sample_rate: rate }
}

// ------------------------------------------------------------------ writing

fn clip16(v: f32) -> i16 {
    round_f32(max_f32(-1.0, min_f32(1.0, v)) * 32767.0) as i16
}

/// 16-bit PCM WAV of `mono` samples in [-1, 1] (clipped, rounded to nearest).
pub fn write16(mono: &[f32], sample_rate: i32) -> Vec<u8> {
    write16_channels(&[mono], sample_rate)
}

/// 16-bit PCM WAV of several channels (interleaved); the shortest channel sets the length.
pub fn write16_channels<C: AsRef<[f32]>>(channels: &[C], sample_rate: i32) -> Vec<u8> {
    let n = channels.iter().map(|c| c.as_ref().len()).min().unwrap_or(0);
    let ch = channels.len();
    let mut b = header(n * ch * 2, ch, sample_rate, 1, 16);
    for i in 0..n {
        for c in channels {
            b.extend_from_slice(&clip16(c.as_ref()[i]).to_le_bytes());
        }
    }
    b
}

/// 32-bit float WAV (lossless for float audio).
pub fn write_float<C: AsRef<[f32]>>(channels: &[C], sample_rate: i32) -> Vec<u8> {
    let n = channels.iter().map(|c| c.as_ref().len()).min().unwrap_or(0);
    let ch = channels.len();
    let mut b = header(n * ch * 4, ch, sample_rate, 3, 32);
    for i in 0..n {
        for c in channels {
            b.extend_from_slice(&c.as_ref()[i].to_le_bytes());
        }
    }
    b
}

fn header(data_bytes: usize, channels: usize, rate: i32, format: u16, bits: i32) -> Vec<u8> {
    let mut b = Vec::with_capacity(44 + data_bytes);
    let ch = channels as i32;
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&((36 + data_bytes) as i32).to_le_bytes());
    b.extend_from_slice(b"WAVE");
    b.extend_from_slice(b"fmt ");
    b.extend_from_slice(&16i32.to_le_bytes());
    b.extend_from_slice(&format.to_le_bytes());
    b.extend_from_slice(&(channels as u16).to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    // Java's int arithmetic wraps
    b.extend_from_slice(&rate.wrapping_mul(ch).wrapping_mul(bits).wrapping_div(8).to_le_bytes());
    b.extend_from_slice(&((ch.wrapping_mul(bits) / 8) as u16).to_le_bytes());
    b.extend_from_slice(&(bits as u16).to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&(data_bytes as i32).to_le_bytes());
    b
}

/// Concatenates mono pieces.
pub fn concat(pieces: &[Vec<f32>]) -> Vec<f32> {
    pieces.concat()
}
