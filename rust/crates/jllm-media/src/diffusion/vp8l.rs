//! Port of `diffusion/Vp8l.java`: a lossless WebP (VP8L) encoder written from the format specification (RFC 9649)
//! so animated WebP files can be made without a library.
//!
//! Subtract green, a 16×16-block predictor transform (the best of 14 predictors per block, residual modulo 256 per
//! channel), LZ77 back references to the left / above pixel for runs of at least 4 equal residuals, and five
//! canonical prefix codes (green + length / red / blue / alpha / distance) with lengths limited to 15 and
//! run-length coded code lengths. No colour cache, colour indexing, cross-colour transform or meta prefix images.
//! `encode` returns the payload of a `VP8L` chunk; its bytes must match Java's exactly.

#![forbid(unsafe_code)]

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use jllm_base::{Error, Result};

const BLOCK_BITS: usize = 4;
const MAX_CODE_LENGTH: usize = 15;
const CODE_LENGTH_ORDER: [usize; 19] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

// ------------------------------------------------------------------ bit writer (least significant bit first)

struct Bits {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl Bits {
    fn new() -> Bits {
        Bits { out: Vec::new(), acc: 0, n: 0 }
    }

    fn put(&mut self, value: u32, bits: u32) {
        if bits == 0 {
            return;
        }
        let mask = (1u64 << bits) - 1;
        self.acc |= (u64::from(value) & mask) << self.n;
        self.n += bits;
        while self.n >= 8 {
            self.out.push((self.acc & 255) as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.n > 0 {
            self.out.push((self.acc & 255) as u8);
        }
        self.out
    }
}

// ------------------------------------------------------------------ prefix codes

/// A canonical prefix code: lengths per symbol and the codes, bit-reversed for the LSB-first stream.
struct Code {
    lens: Vec<u32>,
    codes: Vec<u32>,
    /// exactly one symbol in use: it costs zero bits.
    single: bool,
}

impl Code {
    fn new(lens: &[usize], max_len: usize) -> Code {
        let used = lens.iter().filter(|&&l| l > 0).count();
        let single = used == 1;
        let mut codes = vec![0u32; lens.len()];
        let mut count = vec![0usize; max_len + 2];
        for &l in lens {
            count[l] += 1;
        }
        count[0] = 0;
        let mut next = vec![0usize; max_len + 2];
        let mut code = 0usize;
        for l in 1..=max_len {
            code = (code + count[l - 1]) << 1;
            next[l] = code;
        }
        for (s, &l) in lens.iter().enumerate() {
            if l > 0 {
                let c = next[l];
                next[l] += 1;
                let mut r = 0u32;
                for i in 0..l {
                    r = (r << 1) | ((c >> i) as u32 & 1);
                }
                codes[s] = r;
            }
        }
        Code { lens: lens.iter().map(|&l| l as u32).collect(), codes, single }
    }

    fn write(&self, b: &mut Bits, sym: usize) {
        if self.single {
            return;
        }
        b.put(self.codes[sym], self.lens[sym]);
    }
}

/// Code lengths for the given symbol counts, none longer than `limit`.
fn lengths(counts: &[i64], limit: usize) -> Vec<usize> {
    let n = counts.len();
    let mut lens = vec![0usize; n];
    let used = counts.iter().filter(|&&c| c > 0).count();
    if used == 0 {
        return lens;
    }
    if used == 1 {
        for i in 0..n {
            if counts[i] > 0 {
                lens[i] = 1;
            }
        }
        return lens;
    }
    let mut floor: i64 = 1;
    loop {
        let w: Vec<i64> = counts
            .iter()
            .map(|&c| if c > 0 { c.max(floor) } else { 0 })
            .collect();
        let max = huffman(&w, &mut lens);
        if max <= limit {
            return lens;
        }
        floor = floor.wrapping_mul(2);
    }
}

fn huffman(w: &[i64], lens: &mut [usize]) -> usize {
    let n = w.len();
    lens.fill(0);
    // nodes: leaves 0..n-1, internal n..; parent[] gives the tree. Ties compare the node id ascending, like
    // Java's PriorityQueue comparator on {weight, id}.
    let mut pq: BinaryHeap<Reverse<(i64, usize)>> = BinaryHeap::new();
    let mut parent = vec![-1i64; 2 * n];
    for (i, &wi) in w.iter().enumerate() {
        if wi > 0 {
            pq.push(Reverse((wi, i)));
        }
    }
    let mut next = n;
    while pq.len() > 1 {
        let Reverse((wa, ia)) = pq.pop().unwrap();
        let Reverse((wb, ib)) = pq.pop().unwrap();
        parent[ia] = next as i64;
        parent[ib] = next as i64;
        pq.push(Reverse((wa.wrapping_add(wb), next)));
        next += 1;
    }
    let mut max = 0usize;
    for i in 0..n {
        if w[i] > 0 {
            let mut d = 0usize;
            let mut p = parent[i];
            while p >= 0 {
                d += 1;
                p = parent[p as usize];
            }
            lens[i] = d.max(1);
            max = max.max(lens[i]);
        }
    }
    max
}

/// Writes the description of a prefix code over `lens.len()` symbols.
fn write_code(b: &mut Bits, lens: &[usize]) {
    let used: Vec<usize> = lens
        .iter()
        .enumerate()
        .filter_map(|(i, &l)| if l > 0 { Some(i) } else { None })
        .collect();
    if used.is_empty() || (used.len() <= 2 && *used.last().unwrap() < 256) {
        // "simple" code: one or two symbols below 256
        b.put(1, 1);
        let count = used.len().max(1);
        b.put((count - 1) as u32, 1);
        let s0 = used.first().copied().unwrap_or(0);
        if s0 <= 1 {
            b.put(0, 1);
            b.put(s0 as u32, 1);
        } else {
            b.put(1, 1);
            b.put(s0 as u32, 8);
        }
        if count == 2 {
            b.put(used[1] as u32, 8);
        }
        return;
    }
    b.put(0, 1);
    // run-length tokens of the code lengths: (symbol, extra bits value, extra bit count)
    let mut tokens: Vec<(usize, u32, u32)> = Vec::new();
    let n = lens.len();
    let mut i = 0usize;
    let mut prev = 8usize; // the initial "previous non-zero length" of the format
    while i < n {
        let l = lens[i];
        let mut run = 1usize;
        while i + run < n && lens[i + run] == l {
            run += 1;
        }
        if l == 0 {
            let mut left = run;
            while left >= 11 {
                let r = left.min(138);
                tokens.push((18, (r - 11) as u32, 7));
                left -= r;
            }
            if left >= 3 {
                tokens.push((17, (left - 3) as u32, 3));
                left = 0;
            }
            while left > 0 {
                tokens.push((0, 0, 0));
                left -= 1;
            }
        } else {
            let mut left = run;
            if l != prev {
                tokens.push((l, 0, 0));
                prev = l;
                left -= 1;
            }
            while left >= 3 {
                let r = left.min(6);
                tokens.push((16, (r - 3) as u32, 2));
                left -= r;
            }
            while left > 0 {
                tokens.push((l, 0, 0));
                left -= 1;
            }
        }
        i += run;
    }
    let mut cl_counts = vec![0i64; 19];
    for t in &tokens {
        cl_counts[t.0] += 1;
    }
    let cl_lens = lengths(&cl_counts, 7);
    let cl = Code::new(&cl_lens, 7);
    let mut last = 3usize;
    for k in 0..19 {
        if cl_lens[CODE_LENGTH_ORDER[k]] > 0 {
            last = last.max(k);
        }
    }
    b.put((last + 1 - 4) as u32, 4);
    for k in 0..=last {
        b.put(cl_lens[CODE_LENGTH_ORDER[k]] as u32, 3);
    }
    b.put(0, 1); // max_symbol = the alphabet size
    for &(sym, extra, bits) in &tokens {
        cl.write(b, sym);
        b.put(extra, bits);
    }
}

// ------------------------------------------------------------------ LZ77 value coding

/// Prefix symbol and extra bits of a length or distance value (the format's `PrefixEncodeBits`).
fn prefix(value: u32) -> (u32, u32, u32) {
    if value <= 4 {
        return (value - 1, 0, 0);
    }
    let v = value - 1;
    let highest = 31 - v.leading_zeros();
    let second = (v >> (highest - 1)) & 1;
    let extra_bits = highest - 1;
    let extra = v & ((1u32 << extra_bits) - 1);
    (2 * highest + second, extra_bits, extra)
}

// ------------------------------------------------------------------ pixel coding

/// A coded image: for each position either a literal (`len == 0`) or a copy of `len` pixels from `dist_code`.
#[derive(Clone, Copy)]
struct Tok {
    pixel: u32,
    len: usize,
    dist_code: u32,
}

fn tokenize(px: &[u32], w: usize) -> Vec<Tok> {
    let mut out = Vec::new();
    let n = px.len();
    let mut i = 0usize;
    while i < n {
        let mut best_len = 0usize;
        let mut best_code = 0u32;
        if i >= 1 {
            let mut l = 0usize;
            while i + l < n && l < 4096 && px[i + l] == px[i + l - 1] {
                l += 1;
            }
            if l > best_len {
                best_len = l;
                best_code = 2; // plane code 2 = (1, 0): the pixel on the left
            }
        }
        if i >= w && w > 1 {
            let mut l = 0usize;
            while i + l < n && l < 4096 && px[i + l] == px[i + l - w] {
                l += 1;
            }
            if l > best_len {
                best_len = l;
                best_code = 1; // plane code 1 = (0, 1): the pixel above
            }
        }
        if best_len >= 4 {
            out.push(Tok { pixel: 0, len: best_len, dist_code: best_code });
            i += best_len;
        } else {
            out.push(Tok { pixel: px[i], len: 0, dist_code: 0 });
            i += 1;
        }
    }
    out
}

/// Writes an ARGB image with the format's entropy coding: no colour cache, [no] meta prefix image, five prefix
/// codes, then the pixels.
fn write_image(b: &mut Bits, px: &[u32], w: usize, h: usize, main: bool) {
    b.put(0, 1); // no colour cache
    if main {
        b.put(0, 1); // one prefix-code group for the whole image
    }
    let toks = tokenize(px, w);
    let mut cg = vec![0i64; 256 + 24];
    let mut cr = vec![0i64; 256];
    let mut cb = vec![0i64; 256];
    let mut ca = vec![0i64; 256];
    let mut cd = vec![0i64; 40];
    for t in &toks {
        if t.len == 0 {
            cg[((t.pixel >> 8) & 255) as usize] += 1;
            cr[((t.pixel >> 16) & 255) as usize] += 1;
            cb[(t.pixel & 255) as usize] += 1;
            ca[((t.pixel >> 24) & 255) as usize] += 1;
        } else {
            cg[256 + prefix(t.len as u32).0 as usize] += 1;
            cd[prefix(t.dist_code).0 as usize] += 1;
        }
    }
    let lg = lengths(&cg, MAX_CODE_LENGTH);
    let lr = lengths(&cr, MAX_CODE_LENGTH);
    let lb = lengths(&cb, MAX_CODE_LENGTH);
    let la = lengths(&ca, MAX_CODE_LENGTH);
    let ld = lengths(&cd, MAX_CODE_LENGTH);
    write_code(b, &lg);
    write_code(b, &lr);
    write_code(b, &lb);
    write_code(b, &la);
    write_code(b, &ld);
    let g = Code::new(&lg, MAX_CODE_LENGTH);
    let r = Code::new(&lr, MAX_CODE_LENGTH);
    let bl = Code::new(&lb, MAX_CODE_LENGTH);
    let a = Code::new(&la, MAX_CODE_LENGTH);
    let d = Code::new(&ld, MAX_CODE_LENGTH);
    for t in &toks {
        if t.len == 0 {
            g.write(b, ((t.pixel >> 8) & 255) as usize);
            r.write(b, ((t.pixel >> 16) & 255) as usize);
            bl.write(b, (t.pixel & 255) as usize);
            a.write(b, ((t.pixel >> 24) & 255) as usize);
        } else {
            let p = prefix(t.len as u32);
            g.write(b, 256 + p.0 as usize);
            b.put(p.2, p.1);
            let q = prefix(t.dist_code);
            d.write(b, q.0 as usize);
            b.put(q.2, q.1);
        }
    }
    let _ = (w, h);
}

// ------------------------------------------------------------------ predictors

fn avg2(a: u32, b: u32) -> u32 {
    (((a ^ b) & 0xfefe_fefe) >> 1).wrapping_add(a & b)
}

fn clamp(v: i32) -> i32 {
    v.clamp(0, 255)
}

fn select(l: u32, t: u32, tl: u32) -> u32 {
    let mut pl = 0i32;
    let mut pt = 0i32;
    for s in [0u32, 8, 16, 24] {
        let cl = ((l >> s) & 255) as i32;
        let ct = ((t >> s) & 255) as i32;
        let ctl = ((tl >> s) & 255) as i32;
        let p = cl + ct - ctl;
        pl += (p - cl).abs();
        pt += (p - ct).abs();
    }
    if pl < pt { l } else { t }
}

fn add_sub_full(a: u32, b: u32, c: u32) -> u32 {
    let mut out = 0u32;
    for s in [0u32, 8, 16, 24] {
        let v = clamp(((a >> s) & 255) as i32 + ((b >> s) & 255) as i32 - ((c >> s) & 255) as i32);
        out |= (v as u32) << s;
    }
    out
}

fn add_sub_half(a: u32, b: u32) -> u32 {
    let mut out = 0u32;
    for s in [0u32, 8, 16, 24] {
        let ca = ((a >> s) & 255) as i32;
        let cb = ((b >> s) & 255) as i32;
        let v = clamp(ca + (ca - cb) / 2);
        out |= (v as u32) << s;
    }
    out
}

/// The 14 predictors of the format (Java `Vp8l.predict`).
pub(crate) fn predict(mode: usize, l: u32, t: u32, tr: u32, tl: u32) -> Result<u32> {
    let p = match mode {
        0 => 0xff00_0000,
        1 => l,
        2 => t,
        3 => tr,
        4 => tl,
        5 => avg2(avg2(l, tr), t),
        6 => avg2(l, tl),
        7 => avg2(l, t),
        8 => avg2(tl, t),
        9 => avg2(t, tr),
        10 => avg2(avg2(l, tl), avg2(t, tr)),
        11 => select(l, t, tl),
        12 => add_sub_full(l, t, tl),
        13 => add_sub_half(avg2(l, t), tl),
        _ => return Err(Error::invalid(format!("predictor {mode}"))),
    };
    Ok(p)
}

fn sub(a: u32, b: u32) -> u32 {
    let mut out = 0u32;
    for s in [0u32, 8, 16, 24] {
        let v = (((a >> s) & 255).wrapping_sub((b >> s) & 255)) & 255;
        out |= v << s;
    }
    out
}

fn cost(residual: u32) -> i32 {
    let mut c = 0i32;
    for s in [0u32, 8, 16, 24] {
        let v = ((residual >> s) & 255) as i32;
        c += v.min(256 - v);
    }
    c
}

/// The mode (0..13) of every 16 × 16 block, and the residual image.
fn predictor_modes(px: &[u32], w: usize, h: usize, bw: usize, bh: usize) -> Vec<usize> {
    let bs = 1usize << BLOCK_BITS;
    let mut modes = vec![0usize; bw * bh];
    for by in 0..bh {
        for bx in 0..bw {
            let mut total = [0i64; 14];
            for y in (by * bs)..h.min((by + 1) * bs) {
                for x in (bx * bs)..w.min((bx + 1) * bs) {
                    if x == 0 || y == 0 {
                        continue; // the first row and column have fixed predictors
                    }
                    let l = px[y * w + x - 1];
                    let t = px[(y - 1) * w + x];
                    let tl = px[(y - 1) * w + x - 1];
                    let tr = if x == w - 1 { px[y * w] } else { px[(y - 1) * w + x + 1] };
                    let p = px[y * w + x];
                    for m in 0..14 {
                        let pred = predict(m, l, t, tr, tl).unwrap();
                        total[m] += cost(sub(p, pred)) as i64;
                    }
                }
            }
            let mut best = 1usize;
            for m in 0..14 {
                if total[m] < total[best] {
                    best = m;
                }
            }
            modes[by * bw + bx] = best;
        }
    }
    modes
}

fn residuals(px: &[u32], w: usize, h: usize, modes: &[usize], bw: usize) -> Vec<u32> {
    let mut out = vec![0u32; px.len()];
    let bs = 1usize << BLOCK_BITS;
    for y in 0..h {
        for x in 0..w {
            let pred;
            if y == 0 && x == 0 {
                pred = 0xff00_0000;
            } else if y == 0 {
                pred = px[x - 1];
            } else if x == 0 {
                pred = px[(y - 1) * w];
            } else {
                let mode = modes[(y / bs) * bw + x / bs];
                let tr = if x == w - 1 { px[y * w] } else { px[(y - 1) * w + x + 1] };
                pred = predict(mode, px[y * w + x - 1], px[(y - 1) * w + x], tr, px[(y - 1) * w + x - 1])
                    .unwrap();
            }
            out[y * w + x] = sub(px[y * w + x], pred);
        }
    }
    out
}

// ------------------------------------------------------------------ entry point

/// Encodes an opaque RGB picture as the payload of a `VP8L` chunk.
/// `rgb[(y·w + x)·3 + c]`.
pub fn encode(w: usize, h: usize, rgb: &[u8]) -> Result<Vec<u8>> {
    if w < 1 || h < 1 || w > 16384 || h > 16384 {
        return Err(Error::invalid(format!(
            "WebP pictures are 1..16384 pixels on a side, got {w}x{h}"
        )));
    }
    if rgb.len() != w * h * 3 {
        return Err(Error::invalid(format!(
            "rgb has {} bytes for {w}x{h}",
            rgb.len()
        )));
    }
    let mut px = vec![0u32; w * h];
    for i in 0..px.len() {
        let r = i32::from(rgb[i * 3]);
        let g = i32::from(rgb[i * 3 + 1]);
        let bl = i32::from(rgb[i * 3 + 2]);
        // subtract green: red and blue relative to green
        px[i] = 0xff00_0000
            | ((((r - g) & 255) as u32) << 16)
            | ((g as u32) << 8)
            | (((bl - g) & 255) as u32);
    }
    let bs = 1usize << BLOCK_BITS;
    let bw = w.div_ceil(bs);
    let bh = h.div_ceil(bs);
    let modes = predictor_modes(&px, w, h, bw, bh);
    let res = residuals(&px, w, h, &modes, bw);
    let mut mode_image = vec![0u32; bw * bh];
    for (i, &m) in modes.iter().enumerate() {
        mode_image[i] = 0xff00_0000 | ((m as u32) << 8);
    }
    let mut b = Bits::new();
    b.put(0x2f, 8);
    b.put((w - 1) as u32, 14);
    b.put((h - 1) as u32, 14);
    b.put(0, 1); // alpha_is_used
    b.put(0, 3); // version
    b.put(1, 1); // a transform follows
    b.put(2, 2); //   SUBTRACT_GREEN
    b.put(1, 1);
    b.put(0, 2); //   PREDICTOR
    b.put((BLOCK_BITS - 2) as u32, 3);
    write_image(&mut b, &mode_image, bw, bh, false);
    b.put(0, 1); // no more transforms
    write_image(&mut b, &res, w, h, true);
    Ok(b.finish())
}
