//! Test-only port of `Vp8lDecoder.java`: an independent decoder for the VP8L streams `Vp8l` writes and the
//! animated WebP container `VideoEncoder.webp` writes. Used by `tests/video.rs` for the round-trip checks.
#![allow(dead_code)]

struct Input<'a> {
    d: &'a [u8],
    pos: usize,
    acc: u64,
    nacc: u32,
}

impl<'a> Input<'a> {
    fn new(d: &'a [u8]) -> Input<'a> {
        Input { d, pos: 0, acc: 0, nacc: 0 }
    }

    fn bits(&mut self, n: u32) -> i32 {
        while self.nacc < n {
            if self.pos >= self.d.len() {
                panic!("VP8L data ends early");
            }
            self.acc |= (self.d[self.pos] as u64) << self.nacc;
            self.pos += 1;
            self.nacc += 8;
        }
        let v = (self.acc & ((1u64 << n) - 1)) as i32;
        self.acc >>= n;
        self.nacc -= n;
        v
    }
}

struct Huff {
    count: [i32; 16],
    sorted: Vec<usize>,
    only: i32,
}

impl Huff {
    fn new(lens: &[i32]) -> Huff {
        let mut count = [0i32; 16];
        let mut used = 0usize;
        let mut last = -1i32;
        for (s, &l) in lens.iter().enumerate() {
            if l > 0 {
                count[l as usize] += 1;
                used += 1;
                last = s as i32;
            }
        }
        let only = if used == 1 { last } else { -1 };
        let mut sorted = vec![0usize; used];
        let mut offs = [0usize; 17];
        for l in 1..16 {
            offs[l + 1] = offs[l] + count[l] as usize;
        }
        for (s, &l) in lens.iter().enumerate() {
            if l > 0 {
                sorted[offs[l as usize]] = s;
                offs[l as usize] += 1;
            }
        }
        Huff { count, sorted, only }
    }

    fn read(&self, input: &mut Input) -> i32 {
        if self.only >= 0 {
            return self.only;
        }
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for len in 1..=15 {
            code |= input.bits(1);
            let c = self.count[len];
            if code - c < first {
                return self.sorted[index + (code - first) as usize] as i32;
            }
            index += c as usize;
            first += c;
            first <<= 1;
            code <<= 1;
        }
        panic!("bad prefix code");
    }
}

const ORDER: [usize; 19] = [17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

impl<'a> Input<'a> {
    fn read_code(&mut self, alphabet: usize) -> Huff {
        let mut lens = vec![0i32; alphabet];
        if self.bits(1) == 1 {
            let n = self.bits(1) + 1;
            let first8 = self.bits(1);
            let sym = self.bits(if first8 == 1 { 8 } else { 1 }) as usize;
            lens[sym] = 1;
            if n == 2 {
                let s2 = self.bits(8) as usize;
                lens[s2] = 1;
            }
            return Huff::new(&lens);
        }
        let mut cl = vec![0i32; 19];
        let num = 4 + self.bits(4) as usize;
        for i in 0..num {
            cl[ORDER[i]] = self.bits(3);
        }
        let clh = Huff::new(&cl);
        let mut max_symbol = alphabet as i32;
        if self.bits(1) == 1 {
            let nbits = 2 + 2 * self.bits(3) as u32;
            max_symbol = 2 + self.bits(nbits);
        }
        let mut sym = 0usize;
        let mut prev = 8i32;
        while sym < alphabet {
            let before = max_symbol;
            max_symbol -= 1;
            if before == 0 {
                break;
            }
            let c = clh.read(self);
            if c < 16 {
                lens[sym] = c;
                sym += 1;
                if c != 0 {
                    prev = c;
                }
            } else {
                let (extra, add) = match c {
                    16 => (2u32, 3),
                    17 => (3, 3),
                    _ => (7, 11),
                };
                let mut rep = self.bits(extra) + add;
                let value = if c == 16 { prev } else { 0 };
                if sym + rep as usize > alphabet {
                    panic!("code length run past the alphabet");
                }
                while rep > 0 {
                    lens[sym] = value;
                    sym += 1;
                    rep -= 1;
                }
            }
        }
        Huff::new(&lens)
    }

    fn value(&mut self, symbol: i32) -> i32 {
        if symbol < 4 {
            return symbol + 1;
        }
        let extra = ((symbol - 2) >> 1) as u32;
        let offset = (2 + (symbol & 1)) << extra;
        offset + self.bits(extra) + 1
    }

    fn image(&mut self, w: usize, h: usize, main: bool, mut transforms: Option<&mut Vec<Vec<i32>>>) -> Vec<u32> {
        if main {
            while self.bits(1) == 1 {
                let typ = self.bits(2);
                match typ {
                    2 => {
                        if let Some(t) = transforms.as_deref_mut() {
                            t.push(vec![2]);
                        }
                    }
                    0 => {
                        let sb = (self.bits(3) + 2) as usize;
                        let bw = (w + (1 << sb) - 1) >> sb;
                        let bh = (h + (1 << sb) - 1) >> sb;
                        let modes = self.image(bw, bh, false, None);
                        let mut t = vec![0, sb as i32, bw as i32];
                        t.extend(modes.into_iter().map(|m| m as i32));
                        if let Some(tv) = transforms.as_deref_mut() {
                            tv.push(t);
                        }
                    }
                    _ => panic!("transform {typ} not supported by this test decoder"),
                }
            }
        }
        if self.bits(1) == 1 {
            panic!("colour cache not supported by this test decoder");
        }
        if main && self.bits(1) == 1 {
            panic!("meta prefix image not supported by this test decoder");
        }
        let g = self.read_code(256 + 24);
        let r = self.read_code(256);
        let b = self.read_code(256);
        let a = self.read_code(256);
        let dist = self.read_code(40);
        let mut px = vec![0u32; w * h];
        let mut i = 0usize;
        while i < px.len() {
            let s = g.read(self);
            if s < 256 {
                let rr = r.read(self);
                let bb = b.read(self);
                let aa = a.read(self);
                px[i] = ((aa as u32) << 24) | ((rr as u32) << 16) | ((s as u32) << 8) | bb as u32;
                i += 1;
            } else {
                let len = self.value(s - 256) as usize;
                let _ = &dist;
                let dsym = dist.read(self);
                let code = self.value(dsym);
                let d = if code == 1 {
                    w
                } else if code == 2 {
                    1
                } else if code > 120 {
                    (code - 120) as usize
                } else {
                    panic!("distance code {code} not supported by this test decoder");
                };
                if d > i || i + len > px.len() {
                    panic!("bad back reference");
                }
                for _ in 0..len {
                    px[i] = px[i - d];
                    i += 1;
                }
            }
        }
        px
    }
}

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

fn predict(mode: usize, l: u32, t: u32, tr: u32, tl: u32) -> u32 {
    match mode {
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
        _ => panic!("predictor {mode}"),
    }
}

fn add(a: u32, b: u32) -> u32 {
    let mut out = 0u32;
    for s in [0u32, 8, 16, 24] {
        out |= ((((a >> s) & 255) + ((b >> s) & 255)) & 255) << s;
    }
    out
}

/// Decodes a `VP8L` chunk payload to RGB bytes and `(width, height)`.
pub fn decode(chunk: &[u8]) -> (usize, usize, Vec<u8>) {
    let mut input = Input::new(chunk);
    assert_eq!(input.bits(8), 0x2f, "not a VP8L stream");
    let w = input.bits(14) as usize + 1;
    let h = input.bits(14) as usize + 1;
    input.bits(1);
    assert_eq!(input.bits(3), 0, "unknown VP8L version");
    let mut transforms: Vec<Vec<i32>> = Vec::new();
    let mut px = input.image(w, h, true, Some(&mut transforms));
    for t in transforms.iter().rev() {
        if t[0] == 2 {
            for p in &mut px {
                let old = *p;
                let gr = (old >> 8) & 255;
                let rr = (((old >> 16) & 255) + gr) & 255;
                let bb = ((old & 255) + gr) & 255;
                *p = (old & 0xff00_ff00) | (rr << 16) | bb;
            }
        } else {
            let sb = t[1] as usize;
            let bw = t[2] as usize;
            for y in 0..h {
                for x in 0..w {
                    let pred = if x == 0 && y == 0 {
                        0xff00_0000u32
                    } else if y == 0 {
                        px[x - 1]
                    } else if x == 0 {
                        px[(y - 1) * w]
                    } else {
                        let mode = ((t[3 + (y >> sb) * bw + (x >> sb)] >> 8) & 15) as usize;
                        let tr = if x == w - 1 { px[y * w] } else { px[(y - 1) * w + x + 1] };
                        predict(mode, px[y * w + x - 1], px[(y - 1) * w + x], tr, px[(y - 1) * w + x - 1])
                    };
                    px[y * w + x] = add(px[y * w + x], pred);
                }
            }
        }
    }
    let mut rgb = vec![0u8; w * h * 3];
    for (i, &p) in px.iter().enumerate() {
        rgb[i * 3] = ((p >> 16) & 255) as u8;
        rgb[i * 3 + 1] = ((p >> 8) & 255) as u8;
        rgb[i * 3 + 2] = (p & 255) as u8;
    }
    (w, h, rgb)
}

/// One frame of an animated WebP.
#[derive(Clone, Debug)]
pub struct Frame {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
    pub duration_ms: i64,
}

fn le(f: &[u8], off: usize, n: usize) -> i64 {
    let mut v = 0i64;
    for i in (0..n).rev() {
        v = (v << 8) | i64::from(f[off + i]);
    }
    v
}

/// Parses an animated (or still) lossless WebP file.
pub fn parse_webp(f: &[u8]) -> Result<Vec<Frame>, String> {
    if f.len() < 12 || &f[0..4] != b"RIFF" || &f[8..12] != b"WEBP" {
        return Err("not a RIFF WEBP file".into());
    }
    let riff = le(f, 4, 4);
    if riff != (f.len() - 8) as i64 {
        return Err(format!("RIFF size {riff} does not match the file ({})", f.len() - 8));
    }
    let mut out = Vec::new();
    let mut p = 12usize;
    let mut animated = false;
    let mut cw = 0usize;
    let mut ch = 0usize;
    while p < f.len() {
        let id = std::str::from_utf8(&f[p..p + 4]).unwrap_or("");
        let len = le(f, p + 4, 4) as usize;
        let body = p + 8;
        match id {
            "VP8X" => {
                animated = (f[body] & 2) != 0;
                cw = le(f, body + 4, 3) as usize + 1;
                ch = le(f, body + 7, 3) as usize + 1;
            }
            "VP8L" => {
                let (w, h, rgb) = decode(&f[body..body + len]);
                out.push(Frame { width: w, height: h, rgb, duration_ms: 0 });
            }
            "ANMF" => {
                let w = le(f, body + 6, 3) as usize + 1;
                let h = le(f, body + 9, 3) as usize + 1;
                let dur = le(f, body + 12, 3);
                if le(f, body, 3) != 0 || le(f, body + 3, 3) != 0 || w != cw || h != ch {
                    return Err("frame is not the whole canvas".into());
                }
                let sub = std::str::from_utf8(&f[body + 16..body + 20]).unwrap_or("");
                let sublen = le(f, body + 20, 4) as usize;
                if sub != "VP8L" {
                    return Err(format!("frame chunk {sub}"));
                }
                let (sw, sh, rgb) = decode(&f[body + 24..body + 24 + sublen]);
                if sw != w || sh != h {
                    return Err("frame size mismatch".into());
                }
                out.push(Frame { width: w, height: h, rgb, duration_ms: dur });
            }
            _ => {}
        }
        p = body + len + (len & 1);
    }
    if animated && out.is_empty() {
        return Err("no frames".into());
    }
    Ok(out)
}
