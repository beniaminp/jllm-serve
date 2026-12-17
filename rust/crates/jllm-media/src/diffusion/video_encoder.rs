//! Port of `diffusion/VideoEncoder.java`: turns frames into an animated GIF, an animated lossless WebP or an MP4.
//!
//! * GIF: one 256-colour palette for the whole clip (median cut on a sample of all frames), serpentine
//!   Floyd–Steinberg error diffusion, GIF's variable-width LZW, loops forever. Delays are in centiseconds, rounded
//!   so the running total is exact; browsers treat 0 / 1 cs as 10 cs, so above 50 fps frames are dropped to keep
//!   every delay at least 2 cs and the clip's length.
//! * WebP: the `VP8X` / `ANIM` / `ANMF` container around one [`super::vp8l`] lossless bitstream per frame; loops
//!   forever, delays in milliseconds rounded with the same running-total rule.
//! * MP4: raw RGB frames piped into ffmpeg (`libx264 -preset medium -crf 17`, falling back to `mpeg4 -q:v 2`),
//!   exactly the Java command line, wrote to a temporary file and read back.
//!
//! GIF and WebP bytes match Java's byte for byte (checked against Java 21 fixtures). MP4 needs an external
//! `ffmpeg`; the tests skip its check when none is on the PATH.

#![forbid(unsafe_code)]

use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use jllm_base::{Error, Result};

use super::imaging::Image;
use super::vp8l;
use crate::javamath::{io_err, max_f32, min_f32, round_f32, round_f64};
use crate::javastr;

/// The file formats (Java `VideoEncoder.Format`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Mp4,
    Webp,
    Gif,
}

impl Format {
    /// `mp4`, `webp`, `gif`; `auto` (or empty) is MP4 when ffmpeg is usable, else WebP.
    pub fn parse(s: Option<&str>, ffmpeg_available: bool) -> Result<Format> {
        let raw = s.unwrap_or("");
        let n = jllm_base::javafmt::trim(raw).to_lowercase();
        match n.as_str() {
            "" | "auto" => Ok(if ffmpeg_available { Format::Mp4 } else { Format::Webp }),
            "mp4" | "h264" => Ok(Format::Mp4),
            "webp" | "awebp" => Ok(Format::Webp),
            "gif" => Ok(Format::Gif),
            _ => Err(Error::invalid(format!(
                "unknown video format '{raw}' (mp4, webp, gif, auto)"
            ))),
        }
    }

    /// The file extension (Java `Format.ext`).
    pub fn ext(self) -> &'static str {
        match self {
            Format::Mp4 => "mp4",
            Format::Webp => "webp",
            Format::Gif => "gif",
        }
    }

    /// The MIME type (Java `Format.mime`).
    pub fn mime(self) -> &'static str {
        match self {
            Format::Mp4 => "video/mp4",
            Format::Webp => "image/webp",
            Format::Gif => "image/gif",
        }
    }
}

/// Encodes frames (all the same size). `ffmpeg` is the executable for MP4 (`resolve_ffmpeg`), may be `None`
/// otherwise.
pub fn encode(frames: &[Image], fps: f64, format: Format, ffmpeg: Option<&str>) -> Result<Vec<u8>> {
    check(frames, fps)?;
    match format {
        Format::Gif => gif(frames, fps),
        Format::Webp => webp(frames, fps),
        Format::Mp4 => mp4(frames, fps, ffmpeg),
    }
}

fn check(frames: &[Image], fps: f64) -> Result<()> {
    if frames.is_empty() {
        return Err(Error::invalid("no frames"));
    }
    if !(fps > 0.0 && fps <= 240.0) {
        return Err(Error::invalid("fps must be above 0 and at most 240"));
    }
    let f0 = &frames[0];
    for f in frames {
        if f.width != f0.width || f.height != f0.height {
            return Err(Error::invalid("all frames must have the same size"));
        }
    }
    Ok(())
}

/// The duration of frame `i` in units of `1/scale` s, rounded so that the running total stays exact.
pub fn delay(i: usize, fps: f64, scale: usize) -> i32 {
    let end = round_f64(((i + 1) * scale) as f64 / fps);
    let start = round_f64((i * scale) as f64 / fps);
    (end - start) as i32
}

/// Browsers (Chromium, Firefox, WebKit) play a GIF delay of 0 or 1 cs as 10 cs; 2 cs is the shortest they honour.
pub const GIF_MIN_DELAY: i32 = 2;

/// The frames a GIF keeps and their delays in cs, as `(frame index, delay)` pairs. Frame `i` starts at
/// `t(i) = round(i · 100 / fps)` cs; a frame is kept when it starts at least [`GIF_MIN_DELAY`] after the last kept
/// one, and each kept frame lasts until the next kept one starts (the last until `t(n)`). Up to 50 fps this keeps
/// every frame with the [`delay`] values; above, frames are dropped rather than given a 1 cs delay, so the clip
/// keeps its length.
pub fn gif_timing(n: usize, fps: f64) -> Vec<(usize, i32)> {
    let mut t = vec![0i64; n + 1];
    for (i, slot) in t.iter_mut().enumerate() {
        *slot = round_f64((i * 100) as f64 / fps);
    }
    let mut kept: Vec<usize> = Vec::new();
    kept.push(0);
    for i in 1..n {
        if t[i] - t[kept[kept.len() - 1]] >= i64::from(GIF_MIN_DELAY) {
            kept.push(i);
        }
    }
    if kept.len() > 1 && t[n] - t[kept[kept.len() - 1]] < i64::from(GIF_MIN_DELAY) {
        kept.pop(); // the last kept frame would be too short: its time goes to the one before
    }
    let mut out = Vec::with_capacity(kept.len());
    for (j, &frame) in kept.iter().enumerate() {
        let end = if j + 1 < kept.len() { t[kept[j + 1]] } else { t[n] };
        let d = (end - t[frame]).max(i64::from(GIF_MIN_DELAY)) as i32;
        out.push((frame, d));
    }
    out
}

// ------------------------------------------------------------------ ffmpeg

/// The ffmpeg executable for a setting: `off` = `None`, `auto` (or empty) = `ffmpeg` on the PATH if it runs,
/// anything else = that path if it runs; `None` when it does not.
pub fn resolve_ffmpeg(setting: Option<&str>) -> Option<String> {
    let s = match setting {
        None => "auto",
        Some(v) => jllm_base::javafmt::trim(v),
    };
    if s.eq_ignore_ascii_case("off") {
        return None;
    }
    let exe = if s.is_empty() || s.eq_ignore_ascii_case("auto") { "ffmpeg" } else { s };
    let mut child = Command::new(exe)
        .args(["-hide_banner", "-version"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return if status.success() { Some(exe.to_string()) } else { None },
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(_) => return None,
        }
    }
}

/// Encodes an MP4 through `ffmpeg` (H.264, falling back to mpeg4).
pub fn mp4(frames: &[Image], fps: f64, ffmpeg: Option<&str>) -> Result<Vec<u8>> {
    let Some(ffmpeg) = ffmpeg else {
        return Err(io_err(
            "MP4 output needs ffmpeg: install it (video.ffmpeg=auto finds it on the PATH) or use webp / gif",
        ));
    };
    check(frames, fps)?;
    let tmp = tempfile::Builder::new()
        .prefix("jllm-video-")
        .suffix(".mp4")
        .tempfile()?;
    let out = tmp.path().to_path_buf();
    let mut first: Option<Error> = None;
    for codec in ["libx264", "mpeg4"] {
        match run_ffmpeg(frames, fps, ffmpeg, codec, &out) {
            Ok(()) => return Ok(std::fs::read(&out)?),
            Err(e) => {
                if first.is_none() {
                    first = Some(e);
                }
            }
        }
    }
    Err(first.unwrap_or_else(|| io_err("ffmpeg failed")))
}

fn run_ffmpeg(frames: &[Image], fps: f64, ffmpeg: &str, codec: &str, out: &Path) -> Result<()> {
    let f0 = &frames[0];
    let codec_args: &[&str] = if codec == "libx264" {
        &["-c:v", "libx264", "-preset", "medium", "-crf", "17"]
    } else {
        &["-c:v", "mpeg4", "-q:v", "2"]
    };
    let size = format!("{}x{}", f0.width, f0.height);
    let fps_text = jllm_base::javafmt::double_to_string(fps);
    let out_text = out.to_string_lossy().into_owned();
    let mut args: Vec<&str> = vec![
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        &size,
        "-framerate",
        &fps_text,
        "-i",
        "-",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
    ];
    args.extend_from_slice(codec_args);
    args.extend_from_slice(&[
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        "-f",
        "mp4",
        &out_text,
    ]);
    let mut child = Command::new(ffmpeg)
        .args(&args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let drain = |mut pipe: Option<std::process::ChildStdout>| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(p) = pipe.as_mut() {
                let _ = p.read_to_end(&mut buf);
            }
            buf
        })
    };
    let out_thread = drain(stdout);
    let err_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut p) = stderr {
            let _ = p.read_to_end(&mut buf);
        }
        buf
    });
    {
        let mut stdin = child.stdin.take();
        if let Some(pipe) = stdin.as_mut() {
            for f in frames {
                if pipe.write_all(&f.rgb).is_err() {
                    // ffmpeg quit early: its message below explains
                    break;
                }
            }
        }
        drop(stdin.take());
    }
    let deadline = Instant::now() + Duration::from_secs(300);
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(io_err("ffmpeg did not finish within 300 s"));
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => {
                let _ = child.kill();
                return Err(Error::Io(e));
            }
        }
    };
    let out_log = out_thread.join().unwrap_or_default();
    let err_log = err_thread.join().unwrap_or_default();
    if !status.success() {
        let mut log = out_log;
        log.extend_from_slice(&err_log);
        let text = String::from_utf8_lossy(&log);
        return Err(io_err(format!(
            "ffmpeg ({codec}) failed: {}",
            javastr::strip(&text)
        )));
    }
    Ok(())
}

// ------------------------------------------------------------------ animated WebP

fn le16(o: &mut Vec<u8>, v: i32) {
    o.push((v & 255) as u8);
    o.push(((v >> 8) & 255) as u8);
}

fn le24(o: &mut Vec<u8>, v: i32) {
    le16(o, v);
    o.push(((v >> 16) & 255) as u8);
}

fn le32(o: &mut Vec<u8>, v: i64) {
    le16(o, (v & 0xffff) as i32);
    le16(o, ((v >> 16) & 0xffff) as i32);
}

fn chunk(o: &mut Vec<u8>, fourcc: &str, data: &[u8]) {
    o.extend_from_slice(fourcc.as_bytes());
    le32(o, data.len() as i64);
    o.extend_from_slice(data);
    if (data.len() & 1) == 1 {
        o.push(0);
    }
}

/// An animated lossless WebP (loops forever). A single frame gives a plain still WebP.
pub fn webp(frames: &[Image], fps: f64) -> Result<Vec<u8>> {
    check(frames, fps)?;
    let f0 = &frames[0];
    let w = f0.width;
    let h = f0.height;
    let mut body: Vec<u8> = Vec::new();
    body.extend_from_slice(b"WEBP");
    if frames.len() == 1 {
        let payload = vp8l::encode(w, h, &f0.rgb)?;
        chunk(&mut body, "VP8L", &payload);
    } else {
        let mut vp8x: Vec<u8> = vec![0x02, 0, 0, 0]; // animation
        le24(&mut vp8x, (w - 1) as i32);
        le24(&mut vp8x, (h - 1) as i32);
        chunk(&mut body, "VP8X", &vp8x);
        let mut anim: Vec<u8> = Vec::new();
        le32(&mut anim, 0xffff_ffff); // background colour (ignored by viewers that blend over the page)
        le16(&mut anim, 0); // loop forever
        chunk(&mut body, "ANIM", &anim);
        for (i, frame) in frames.iter().enumerate() {
            let mut fr: Vec<u8> = Vec::new();
            le24(&mut fr, 0);
            le24(&mut fr, 0);
            le24(&mut fr, (w - 1) as i32);
            le24(&mut fr, (h - 1) as i32);
            le24(&mut fr, delay(i, fps, 1000).max(1));
            fr.push(0x02); // do not blend, do not dispose
            let payload = vp8l::encode(w, h, &frame.rgb)?;
            chunk(&mut fr, "VP8L", &payload);
            chunk(&mut body, "ANMF", &fr);
        }
    }
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(b"RIFF");
    le32(&mut out, body.len() as i64);
    out.extend_from_slice(&body);
    Ok(out)
}

// ------------------------------------------------------------------ animated GIF

/// An animated GIF with one global palette (loops forever).
pub fn gif(frames: &[Image], fps: f64) -> Result<Vec<u8>> {
    check(frames, fps)?;
    let f0 = &frames[0];
    let w = f0.width;
    let h = f0.height;
    let palette = median_cut(frames, 256);
    let mut cache = vec![-1i32; 32768];
    let mut o: Vec<u8> = Vec::new();
    o.extend_from_slice(b"GIF89a");
    le16(&mut o, w as i32);
    le16(&mut o, h as i32);
    o.push(0xF7); // global colour table of 256 entries, 8 bits per primary
    o.push(0);
    o.push(0);
    for &c in &palette {
        o.push(((c >> 16) & 255) as u8);
        o.push(((c >> 8) & 255) as u8);
        o.push((c & 255) as u8);
    }
    if frames.len() > 1 {
        // NETSCAPE2.0: loop forever
        o.extend_from_slice(&[0x21, 0xFF, 0x0B]);
        o.extend_from_slice(b"NETSCAPE2.0");
        o.extend_from_slice(&[0x03, 0x01, 0, 0, 0]);
    }
    for (i, fd) in gif_timing(frames.len(), fps) {
        o.extend_from_slice(&[0x21, 0xF9, 0x04, 0x04]);
        le16(&mut o, fd);
        o.push(0);
        o.push(0);
        o.push(0x2C);
        le16(&mut o, 0);
        le16(&mut o, 0);
        le16(&mut o, w as i32);
        le16(&mut o, h as i32);
        o.push(0);
        let idx = quantize(&frames[i], &palette, &mut cache);
        o.push(8);
        lzw(&mut o, &idx);
        o.push(0);
    }
    o.push(0x3B);
    Ok(o)
}

/// Median-cut palette of up to `colors` colours from a sample of all the frames.
pub fn median_cut(frames: &[Image], colors: usize) -> Vec<i32> {
    let mut total = 0usize;
    for f in frames {
        total += f.width * f.height;
    }
    let step = (total / 120_000).max(1);
    let mut sample = vec![0i32; total / step + 1];
    let mut n = 0usize;
    let mut k = 0usize;
    for f in frames {
        let rgb = &f.rgb;
        for p in 0..rgb.len() / 3 {
            if k.is_multiple_of(step) {
                sample[n] = (i32::from(rgb[p * 3]) << 16)
                    | (i32::from(rgb[p * 3 + 1]) << 8)
                    | i32::from(rgb[p * 3 + 2]);
                n += 1;
            }
            k += 1;
        }
    }
    let mut boxes: Vec<(usize, usize)> = vec![(0, n)];
    while boxes.len() < colors {
        let mut best: Option<usize> = None;
        let mut best_score = 0f64;
        let mut best_axis = 0usize;
        for (bi, &(start, end)) in boxes.iter().enumerate() {
            if end - start < 2 {
                continue;
            }
            let mut lo = [255i32; 3];
            let mut hi = [0i32; 3];
            for &v in &sample[start..end] {
                for c in 0..3 {
                    let x = (v >> (16 - 8 * c)) & 255;
                    if x < lo[c] {
                        lo[c] = x;
                    }
                    if x > hi[c] {
                        hi[c] = x;
                    }
                }
            }
            let count = (end - start) as f64;
            for c in 0..3 {
                let score = f64::from(hi[c] - lo[c]) * count.sqrt();
                if score > best_score {
                    best_score = score;
                    best = Some(bi);
                    best_axis = c;
                }
            }
        }
        let Some(best) = best else { break };
        let (start, end) = boxes[best];
        let shift = 16 - 8 * best_axis;
        let mut keyed: Vec<u64> = Vec::with_capacity(end - start);
        for &v in &sample[start..end] {
            let hi_bits = ((v >> shift) & 255) as u64;
            let lo_bits = u64::from(v as u32);
            keyed.push((hi_bits << 32) | lo_bits);
        }
        keyed.sort_unstable();
        for (i, &kv) in keyed.iter().enumerate() {
            sample[start + i] = kv as u32 as i32;
        }
        let mid = start + (end - start) / 2;
        boxes[best] = (start, mid);
        boxes.push((mid, end));
    }
    let mut pal = vec![0i32; 256];
    for (bi, &(start, end)) in boxes.iter().enumerate() {
        if bi >= 256 {
            break;
        }
        let mut r = 0i64;
        let mut g = 0i64;
        let mut b = 0i64;
        let cnt = ((end - start) as i64).max(1);
        for &v in &sample[start..end] {
            r += i64::from((v >> 16) & 255);
            g += i64::from((v >> 8) & 255);
            b += i64::from(v & 255);
        }
        let rr = (r / cnt) as i32;
        let gg = (g / cnt) as i32;
        let bb = (b / cnt) as i32;
        pal[bi] = (rr << 16) | (gg << 8) | bb;
    }
    pal
}

fn nearest(pal: &[i32], r: i32, g: i32, b: i32, cache: &mut [i32]) -> i32 {
    let key = (((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3)) as usize;
    if cache[key] >= 0 {
        return cache[key];
    }
    let rr = (r & 0xf8) | 4;
    let gg = (g & 0xf8) | 4;
    let bb = (b & 0xf8) | 4;
    let mut best = 0i32;
    let mut bd = i32::MAX;
    for (i, &p) in pal.iter().enumerate() {
        let dr = rr - ((p >> 16) & 255);
        let dg = gg - ((p >> 8) & 255);
        let db = bb - (p & 255);
        let d = 3 * dr * dr + 4 * dg * dg + 2 * db * db;
        if d < bd {
            bd = d;
            best = i as i32;
        }
    }
    cache[key] = best;
    best
}

/// Palette indices of a frame with serpentine Floyd–Steinberg error diffusion.
fn quantize(img: &Image, pal: &[i32], cache: &mut [i32]) -> Vec<u8> {
    let w = img.width as isize;
    let h = img.height as isize;
    let rgb = &img.rgb;
    let mut out = vec![0u8; (w * h) as usize];
    let row = ((w + 2) * 3) as usize;
    let mut err0 = vec![0f32; row];
    let mut err1 = vec![0f32; row];
    let mut cur = &mut err0;
    let mut nxt = &mut err1;
    for y in 0..h {
        nxt.fill(0f32);
        let ltr = (y & 1) == 0;
        for i in 0..w {
            let x = if ltr { i } else { w - 1 - i };
            let dir: isize = if ltr { 1 } else { -1 };
            let mut want = [0i32; 3];
            for c in 0..3usize {
                let v = f32::from(rgb[((y * w + x) * 3) as usize + c]) + cur[((x + 1) * 3) as usize + c];
                want[c] = round_f32(v).clamp(0, 255);
            }
            let idx = nearest(pal, want[0], want[1], want[2], cache);
            out[(y * w + x) as usize] = idx as u8;
            let got = [(pal[idx as usize] >> 16) & 255, (pal[idx as usize] >> 8) & 255, pal[idx as usize] & 255];
            for c in 0..3usize {
                let orig = f32::from(rgb[((y * w + x) * 3) as usize + c]);
                let cur_v = cur[((x + 1) * 3) as usize + c];
                let mut e = orig + cur_v - got[c] as f32;
                e = max_f32(-64f32, min_f32(64f32, e));
                cur[((x + dir + 1) * 3) as usize + c] += e * 7f32 / 16f32;
                nxt[((x - dir + 1) * 3) as usize + c] += e * 3f32 / 16f32;
                nxt[((x + 1) * 3) as usize + c] += e * 5f32 / 16f32;
                nxt[((x + dir + 1) * 3) as usize + c] += e * 1f32 / 16f32;
            }
        }
        std::mem::swap(&mut cur, &mut nxt);
    }
    out
}

/// GIF's variable-width LZW with 8-bit symbols; the output is cut into sub-blocks of at most 255 bytes.
fn lzw(o: &mut Vec<u8>, data: &[u8]) {
    let clear = 256;
    let eoi = 257;
    let mut blocks: Vec<u8> = Vec::new();
    let mut table = vec![0i32; 8209 * 2]; // open addressing: key (prefix << 8 | byte) + 1 and code
    let mut next = 258i32;
    let mut bits = 9i32;
    struct W {
        a: u64,
        n: u32,
    }
    impl W {
        fn put(&mut self, blocks: &mut Vec<u8>, code: i32, width: i32) {
            self.a |= (code as u64) << self.n;
            self.n += width as u32;
            while self.n >= 8 {
                blocks.push((self.a & 255) as u8);
                self.a >>= 8;
                self.n -= 8;
            }
        }
    }
    let mut w = W { a: 0, n: 0 };
    w.put(&mut blocks, clear, bits);
    let mut prefix = i32::from(data[0]);
    for &b in &data[1..] {
        let c = i32::from(b);
        let key = (prefix << 8) | c;
        let mut slot = (key.wrapping_mul(40503) & 0x1fff) as usize;
        let mut found = -1i32;
        while table[slot * 2] != 0 {
            if table[slot * 2] == key + 1 {
                found = table[slot * 2 + 1];
                break;
            }
            slot = (slot + 1) % 8209;
        }
        if found >= 0 {
            prefix = found;
            continue;
        }
        w.put(&mut blocks, prefix, bits);
        if next < 4096 {
            table[slot * 2] = key + 1;
            table[slot * 2 + 1] = next;
            if next == (1 << bits) && bits < 12 {
                bits += 1;
            }
            next += 1;
        } else {
            w.put(&mut blocks, clear, bits);
            table.fill(0);
            next = 258;
            bits = 9;
        }
        prefix = c;
    }
    w.put(&mut blocks, prefix, bits);
    w.put(&mut blocks, eoi, bits);
    if w.n > 0 {
        blocks.push((w.a & 255) as u8);
    }
    for p in (0..blocks.len()).step_by(255) {
        let n = (blocks.len() - p).min(255);
        o.push(n as u8);
        o.extend_from_slice(&blocks[p..p + n]);
    }
}
