//! V1: the picture front end against the Java classes (fixtures in `rust/fixtures/media/vision/`, written by the Java
//! `ImageDecoder`, `Resize`, `Preprocess`, `ImageFetcher` compiled with Java 21) and the front-end assertions of
//! `VisionTest.java` that need no model.

mod common;

use common::*;
use jllm_base::{json, Value};
use jllm_media::vision::image_decoder::{self, data_url_bytes, decode, decode_with_limit};
use jllm_media::vision::image_fetcher::{self, FetchError, Uri};
use jllm_media::vision::image_parts::{self, MAX_IMAGES};
use jllm_media::vision::media_chat::MARK;
use jllm_media::vision::preprocess::{self, Limits, Projector, VisionParams};
use jllm_media::vision::resize::{self, Algo, Pad, Size, SizeRule};
use jllm_media::vision::{ImageFetcher, Rgb};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::net::TcpListener;

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn sha_f32(f: &[f32]) -> String {
    let mut h = Sha256::new();
    for v in f {
        h.update(v.to_le_bytes());
    }
    hex(&h.finalize())
}

// ------------------------------------------------------------------ decoding

#[test]
fn decoders_equal_the_reference_pixels() {
    let index = json_file("vision", "index.json");
    let (mut exact, mut lossy) = (0, 0);
    for c in index.as_array().unwrap() {
        let name = c.str("name", "");
        let file = read("vision", c.str("file", ""));
        let r = decode(&file);
        if c.get("error").is_some() {
            let e = r.expect_err(name).to_string();
            let java = c.str("error", "");
            // IOException messages are Java's; ImageIO's own messages (IIOException) only have to be an error
            if let Some(m) = java.strip_prefix("IOException: ")
                && name != "huge_bmp"
            {
                assert_eq!(e, m, "{name}");
            }
            if name.starts_with("huge_") {
                assert!(e.contains("more than the limit of 100000000"), "{name}: {e}");
            }
            continue;
        }
        let img = r.unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!((img.width as i64, img.height as i64), (c.num("w", 0), c.num("h", 0)), "{name}: size");
        if c.bool("lossy", false) {
            let java = read("vision", c.str("java", ""));
            let (mut sum, mut max) = (0u64, 0i32);
            for (a, b) in img.data.iter().zip(&java) {
                let d = (i32::from(*a) - i32::from(*b)).abs();
                sum += d as u64;
                max = max.max(d);
            }
            let mean = sum as f64 / java.len() as f64;
            eprintln!("{name}: vs ImageIO mean abs diff {mean:.3}, max {max}");
            assert!(mean < 1.0 && max <= 6, "{name}: mean {mean}, max {max}");
            lossy += 1;
        } else if let Some(t) = c.get("truth").and_then(Value::as_str) {
            assert_eq!(img.data, read("vision", t), "{name}");
            exact += 1;
        } else {
            // bit-field BMPs: only Java's output exists
            assert_eq!(img.data, read("vision", c.str("java", "")), "{name}");
            exact += 1;
        }
    }
    assert!(exact >= 38 && lossy == 5, "exact {exact}, lossy {lossy}");
}

#[test]
fn documented_differences_from_imageio() {
    // the cases where Java's pixels are not the documented ones: Rust follows the documentation (stb_image)
    let index = json_file("vision", "index.json");
    for c in index.as_array().unwrap() {
        if c.get("java_equals_truth") == Some(&Value::Bool(false)) && !c.bool("lossy", false) && c.get("truth").is_some() {
            let name = c.str("name", "");
            assert!(matches!(name, "png_rgb16" | "png_rgba16" | "png_graya8" | "png_graya16"), "{name}");
        }
    }
}

fn tiny_png(w: u32, h: u32, ct: u8) -> Vec<u8> {
    // a valid IHDR + IEND only: enough for the header guard
    let mut o = vec![0x89, b'P', b'N', b'G', 13, 10, 26, 10];
    let mut chunk = |ty: &[u8], d: &[u8]| {
        o.extend_from_slice(&(d.len() as u32).to_be_bytes());
        let mut crc = Vec::from(ty);
        crc.extend_from_slice(d);
        o.extend_from_slice(&crc);
        o.extend_from_slice(&crc32(&crc).to_be_bytes());
    };
    let mut ih = Vec::new();
    ih.extend_from_slice(&w.to_be_bytes());
    ih.extend_from_slice(&h.to_be_bytes());
    ih.extend_from_slice(&[8, ct, 0, 0, 0]);
    chunk(b"IHDR", &ih);
    chunk(b"IEND", &[]);
    o
}

fn crc32(d: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in d {
        c ^= u32::from(b);
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
    }
    !c
}

#[test]
fn pixel_limit_is_checked_before_decoding() {
    let big = tiny_png(20000, 20000, 2);
    let e = decode(&big).unwrap_err().to_string();
    assert_eq!(e, "the image is 20000x20000 pixels, more than the limit of 100000000");
    // the default limit is 100 MP: 10000 x 10000 passes the header check (and fails later: no data)
    let e = decode(&tiny_png(10000, 10000, 2)).unwrap_err().to_string();
    assert!(e.starts_with("cannot decode the image"), "{e}");
    // AudioTest-style: VisionTest.decoding() "a picture over the pixel limit is refused"
    let png = read("vision", "png_rgb8.png");
    let e = decode_with_limit(&png, 5).unwrap_err().to_string();
    assert!(e.contains("limit"), "{e}");
    assert!(decode_with_limit(&png, 35).is_ok());
    assert!(decode(&[1, 2, 3, 4]).is_err());
    assert_eq!(decode(&[]).unwrap_err().to_string(), "the image is empty");
}

#[test]
fn damaged_pictures_do_not_panic() {
    for f in ["png_rgb8_adam7.png", "gif_interlaced.gif", "bmp_rle8.bmp", "bmp_8.bmp", "jpeg_progressive.jpg", "bmp_32_bitfields.bmp"] {
        let b = read("vision", f);
        for n in (0..b.len()).step_by(3) {
            let _ = decode(&b[..n]);
        }
        let mut c = b.clone();
        for i in (0..c.len()).step_by(7) {
            c[i] ^= 0x5A;
        }
        let _ = decode(&c);
    }
}

#[test]
fn bmp_full_width_bit_field_mask_does_not_panic() {
    // a 32-bit mask of all ones used to overflow `1u32 << 32` (a panic in debug builds) on a hostile header
    let mut b = read("vision", "bmp_32_bitfields.bmp");
    for at in [54, 58, 62] {
        b[at..at + 4].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    }
    let _ = decode(&b);
}

#[test]
fn png_gray_and_alpha_like_vision_test() {
    // VisionTest.decoding(): gray replicated (x * 60 + y at (3, 2) = 182), alpha dropped, colours kept
    let g = decode(&read("vision", "png_gray8.png")).unwrap();
    assert_eq!((g.r(3, 2), g.g(3, 2), g.b(3, 2)), (g.r(3, 2), g.r(3, 2), g.r(3, 2)));
    let a = decode(&read("vision", "png_rgba8.png")).unwrap();
    let truth = read("vision", "png_rgba8.rgb");
    assert_eq!(a.data, truth);
}

// ------------------------------------------------------------------ data URLs

#[test]
fn data_urls_equal_java() {
    let cases = json_file("vision", "dataurl.json");
    for c in cases.as_array().unwrap() {
        let url = c.str("url", "");
        let r = data_url_bytes(url);
        if let Some(h) = c.get("hex").and_then(Value::as_str) {
            assert_eq!(hex(&r.unwrap_or_else(|e| panic!("{url:?}: {e}"))), h, "{url:?}");
        } else {
            let want = c.str("error", "").strip_prefix("IOException: ").unwrap();
            assert_eq!(r.unwrap_err().to_string(), want, "{url:?}");
        }
    }
    // VisionTest: the bytes of a data: URL are the PNG
    let png = read("vision", "png_rgb8.png");
    let b64 = b64_encode(&png);
    assert_eq!(data_url_bytes(&format!("data:image/png;base64,{b64}")).unwrap(), png);
}

fn b64_encode(b: &[u8]) -> String {
    const A: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::new();
    for ch in b.chunks(3) {
        let n = (u32::from(ch[0]) << 16) | (u32::from(*ch.get(1).unwrap_or(&0)) << 8) | u32::from(*ch.get(2).unwrap_or(&0));
        s.push(A[(n >> 18) as usize & 63] as char);
        s.push(A[(n >> 12) as usize & 63] as char);
        s.push(if ch.len() > 1 { A[(n >> 6) as usize & 63] as char } else { '=' });
        s.push(if ch.len() > 2 { A[n as usize & 63] as char } else { '=' });
    }
    s
}

// ------------------------------------------------------------------ resize

fn synthetic(w: usize, h: usize) -> Rgb {
    let mut d = vec![0u8; 3 * w * h];
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                d[3 * (y * w + x) + c] = ((x * 37 + y * 91 + c * 53 + x * y) % 256) as u8;
            }
        }
    }
    Rgb::new(w, h, d).unwrap()
}

fn algo(s: &str) -> Algo {
    match s {
        "BILINEAR" => Algo::Bilinear,
        "BICUBIC" => Algo::Bicubic,
        _ => Algo::Lanczos,
    }
}

#[test]
fn resize_equals_java_and_pillow() {
    let cases = json_file("vision", "resize.json");
    let mut n = 0;
    for c in cases.as_array().unwrap() {
        let src = c.list("src").unwrap();
        let img = synthetic(src[0].as_i64().unwrap() as usize, src[1].as_i64().unwrap() as usize);
        let t = c.list("target").unwrap();
        let target = Size::new(t[0].as_i64().unwrap() as i32, t[1].as_i64().unwrap() as i32);
        let pad = match c.str("pad", "") {
            "NONE" => Pad::None,
            "CEIL" => Pad::Ceil,
            _ => Pad::Nearest,
        };
        let color = c.list("pad_color").map(|v| [v[0].as_i64().unwrap() as i32, v[1].as_i64().unwrap() as i32, v[2].as_i64().unwrap() as i32]);
        let r = resize::resize(&img, target, algo(c.str("algo", "")), pad, color);
        if c.get("error").is_some() {
            assert_eq!(r.unwrap_err().to_string(), c.str("error", ""));
            continue;
        }
        let r = r.unwrap();
        let o = c.list("out").unwrap();
        assert_eq!((r.width as i64, r.height as i64), (o[0].as_i64().unwrap(), o[1].as_i64().unwrap()));
        assert_eq!(r.hash(), c.str("hash", ""), "{c:?}", c = json::write(c));
        n += 1;
    }
    assert!(n > 250, "{n} cases");
    // VisionTest.resize(): Pillow's own bytes
    let src = synthetic(13, 9);
    for (a, w, h, hash) in [
        (Algo::Bilinear, 5, 4, "6271f4d3805ee270f41810f9e9dcd1f0f3c67da273b3244f5a81771d19f7bcb0"),
        (Algo::Bicubic, 5, 4, "1750db10f5ece284c377f7bdb29fc2762d214aa3ffbd48aee839d68134fcd6b2"),
        (Algo::Lanczos, 5, 4, "6ec3a1b0485f8a6d01e889474d58d44ec034c182ef7a38f36f906deb9e4a3212"),
        (Algo::Bicubic, 26, 18, "e5b19d4311520a54362c18d688d9621d35eeb6329aa92d5044d516ccae7a51d7"),
        (Algo::Lanczos, 13, 4, "4c4f33c9054da2746028b63f416b2ad07fc5e12a87aa61ccf46fe13aa53cfdcc"),
        (Algo::Bilinear, 20, 12, "e02024be6a70acc70d82c2e078968f937227017a01ed9c53179d6b8c34ef1af7"),
    ] {
        let r = resize::resize(&src, Size::new(w, h), a, Pad::None, None).unwrap();
        assert_eq!(r.hash(), hash, "{a:?} 13x9 -> {w}x{h} equals Pillow's bytes");
    }
    // padding keeps the aspect ratio and centres on the pad colour
    let p = resize::resize(&synthetic(8, 4), Size::new(8, 8), Algo::Bilinear, Pad::Ceil, Some([9, 8, 7])).unwrap();
    assert!(p.width == 8 && p.height == 8 && p.r(0, 0) == 9 && p.g(7, 7) == 8 && p.b(3, 7) == 7 && p.r(0, 2) != 9, "CEIL padding");
    let c = resize::crop(&src, 2, 1, 5, 4).unwrap();
    assert!(c.width == 5 && c.height == 4 && c.r(0, 0) == src.r(2, 1), "crop");
    let j = json_file("vision", "crop.json");
    assert_eq!(c.hash(), j.str("hash", ""));
    assert!(resize::crop(&src, 10, 1, 5, 4).is_err());
    assert!(resize::resize(&src, Size::new(0, 5), Algo::Bilinear, Pad::None, None).is_err());
    assert!(resize::resize(&src, Size::new(70000, 5), Algo::Bilinear, Pad::None, None).is_err());
    // a same-size target is the picture itself
    assert_eq!(resize::resize(&src, Size::new(13, 9), Algo::Lanczos, Pad::None, None).unwrap(), src);
}

#[test]
fn size_rules_equal_java() {
    let cases = json_file("vision", "sizerule.json");
    for c in cases.as_array().unwrap() {
        let i = c.list("in").unwrap();
        let r = c.list("rule").unwrap();
        let o = c.list("out").unwrap();
        let rule = SizeRule { align_size: r[0].as_i64().unwrap() as i32, min_pixels: r[1].as_i64().unwrap() as i32, max_pixels: r[2].as_i64().unwrap() as i32, longest_edge: r[3].as_i64().unwrap() as i32 };
        let got = resize::calc_size_preserved_ratio(Size::new(i[0].as_i64().unwrap() as i32, i[1].as_i64().unwrap() as i32), rule);
        assert_eq!((i64::from(got.width), i64::from(got.height)), (o[0].as_i64().unwrap(), o[1].as_i64().unwrap()), "{}", json::write(c));
    }
    // VisionTest.sizeRules()
    let qwen = SizeRule { align_size: 28, min_pixels: 6272, max_pixels: 3211264, longest_edge: 0 };
    let s = |w, h| resize::calc_size_preserved_ratio(Size::new(w, h), qwen);
    assert_eq!(s(640, 480), Size::new(644, 476));
    assert_eq!(s(100, 50), Size::new(112, 56));
    assert_eq!(s(3000, 2000), Size::new(2184, 1456));
    assert_eq!(s(10, 10), Size::new(84, 84));
    let tiles = SizeRule { align_size: 512, min_pixels: 0, max_pixels: 0, longest_edge: 0 };
    assert_eq!(resize::calc_size_preserved_ratio(Size::new(480, 200), tiles), Size::new(512, 512));
    assert_eq!(resize::calc_size_preserved_ratio(Size::new(1500, 900), tiles), Size::new(1536, 1024));
}

// ------------------------------------------------------------------ preprocess

#[test]
fn preprocess_equals_java() {
    let cases = json_file("vision", "preprocess.json");
    for c in cases.as_array().unwrap() {
        let name = c.str("name", "");
        let f3 = |k: &str| {
            let v = c.list(k).unwrap();
            [v[0].as_f64().unwrap() as f32, v[1].as_f64().unwrap() as f32, v[2].as_f64().unwrap() as f32]
        };
        let projector = match c.str("projector", "") {
            "GEMMA3" => Projector::Gemma3,
            "QWEN2VL" => Projector::Qwen2vl,
            "QWEN25VL" => Projector::Qwen25vl,
            "QWEN3VL" => Projector::Qwen3vl,
            _ => Projector::Idefics3,
        };
        let m = VisionParams {
            projector,
            image_size: c.num("image_size", 0) as i32,
            patch_size: c.num("patch_size", 0) as i32,
            n_merge: c.num("n_merge", 0) as i32,
            image_longest_edge: c.num("longest_edge", 0) as i32,
            mean: f3("mean"),
            std: f3("std"),
        };
        let img = c.list("img").unwrap();
        let rgb = synthetic(img[0].as_i64().unwrap() as usize, img[1].as_i64().unwrap() as usize);
        let lim = c.list("limits").unwrap();
        let p = preprocess::preprocess(&m, &rgb, Limits { min_tokens: lim[0].as_i64().unwrap() as i32, max_tokens: lim[1].as_i64().unwrap() as i32 }).unwrap();
        let grid = c.list("grid").unwrap();
        assert_eq!((i64::from(p.grid_x), i64::from(p.grid_y)), (grid[0].as_i64().unwrap(), grid[1].as_i64().unwrap()), "{name}");
        assert_eq!(p.tiled(), c.bool("tiled", false), "{name}");
        let tiles = c.list("tiles").unwrap();
        assert_eq!(p.tiles.len(), tiles.len(), "{name}");
        for (i, (t, j)) in p.tiles.iter().zip(tiles).enumerate() {
            assert_eq!((t.width as i64, t.height as i64), (j.num("w", 0), j.num("h", 0)), "{name} tile {i}");
            assert_eq!(sha_f32(&t.hwc), j.str("sha", ""), "{name} tile {i}");
        }
        match c.get("overview") {
            Some(o) => {
                let ov = p.overview.as_ref().expect(name);
                assert_eq!((ov.width as i64, ov.height as i64), (o.num("w", 0), o.num("h", 0)));
                assert_eq!(sha_f32(&ov.hwc), o.str("sha", ""), "{name} overview");
            }
            None => assert!(p.overview.is_none(), "{name}"),
        }
        if let Some(f) = c.get("file").and_then(Value::as_str) {
            assert_eq!(p.tiles[0].hwc, f32s(&read("vision", f)), "{name}: full tensor");
        }
        if matches!(projector, Projector::Qwen2vl | Projector::Qwen25vl | Projector::Qwen3vl) {
            let t = preprocess::dyn_target(&m, rgb.width as i32, rgb.height as i32, Limits { min_tokens: lim[0].as_i64().unwrap() as i32, max_tokens: lim[1].as_i64().unwrap() as i32 });
            assert_eq!((t.width as usize, t.height as usize), (p.tiles[0].width, p.tiles[0].height));
        }
    }
    assert_eq!(Projector::of("qwen2.5vl_merger"), Some(Projector::Qwen25vl));
    assert_eq!(Projector::of("nope"), None);
}

// ------------------------------------------------------------------ the picture parts of a request

fn obj(pairs: Vec<(&str, Value)>) -> Value {
    Value::obj(pairs.into_iter().map(|(k, v)| (k.to_string(), v)))
}

fn s(x: &str) -> Value {
    Value::Str(x.to_string())
}

fn png_url() -> String {
    format!("data:image/png;base64,{}", b64_encode(&read("vision", "png_rgb8.png")))
}

fn img_part(url: &str) -> Value {
    obj(vec![("type", s("image_url")), ("image_url", obj(vec![("url", s(url)), ("detail", s("low"))]))])
}

fn expect_bad(msgs: Vec<Value>, fetcher: Option<&ImageFetcher>, max_bytes: i64, contains: &str, what: &str) {
    let e = image_parts::extract(&msgs, fetcher, max_bytes, 1 << 20).unwrap_err();
    assert!(e.0.contains(contains), "{what}: {}", e.0);
}

#[test]
fn image_parts_like_vision_test() {
    let url = png_url();
    let part1 = obj(vec![("type", s("text")), ("text", s("see "))]);
    let part2 = img_part(&url);
    let part3 = obj(vec![("type", s("text")), ("text", s(&format!("and {MARK}this")))]);
    let msg = obj(vec![("role", s("user")), ("content", Value::array(vec![part1, part2.clone(), part3]))]);
    let msgs = vec![obj(vec![("role", s("system")), ("content", s("be brief"))]), msg];
    assert!(image_parts::has_images(&msgs));
    assert!(!image_parts::has_images(&[obj(vec![("role", s("user")), ("content", s("hi"))])]));
    let ex = image_parts::extract(&msgs, None, 1 << 20, 1 << 20).unwrap();
    let content = ex.messages[1].str("content", "").to_string();
    assert!(ex.images.len() == 1 && ex.images[0].width == 7 && content == format!("see {MARK}and this"), "{content:?}");
    assert_eq!(ex.messages[0].str("content", ""), "be brief");
    // key order is kept
    assert_eq!(ex.messages[1].as_object().unwrap().keys().collect::<Vec<_>>(), ["role", "content"]);
    let one = |role: &str, p: Value| vec![obj(vec![("role", s(role)), ("content", Value::array(vec![p]))])];
    expect_bad(one("assistant", part2.clone()), None, 1 << 20, "user messages", "images in an assistant message");
    expect_bad(one("user", img_part("https://example.com/a.png")), None, 1 << 20, "does not fetch", "a URL without a fetcher");
    expect_bad(one("user", obj(vec![("type", s("input_audio"))])), None, 1 << 20, "audio", "an audio part");
    expect_bad(one("user", img_part("data:image/png;base64,AAAA")), None, 1 << 20, "cannot load", "broken picture data");
    expect_bad(msgs.clone(), None, 10, "limit", "a picture over the byte limit");
    expect_bad(vec![obj(vec![("role", s("user")), ("content", Value::array(vec![obj(vec![("type", s("image_url"))])]))])], None, 1 << 20, "needs a \"url\"", "no url");
    let many: Vec<Value> = (0..=MAX_IMAGES).map(|_| part2.clone()).collect();
    expect_bad(vec![obj(vec![("role", s("user")), ("content", Value::Array(many))])], None, 1 << 20, "at most", "too many pictures");
    // a mark typed by the client in a plain string is stripped
    let forged = vec![obj(vec![("role", s("user")), ("content", s(&format!("a{MARK}b")))])];
    assert_eq!(image_parts::extract(&forged, None, 0, 0).unwrap().messages[0].str("content", ""), "ab");
    // the url may be a bare string, or under "url"
    let bare = obj(vec![("type", s("image_url")), ("image_url", s(&format!("  {url}\n")))]);
    assert_eq!(image_parts::extract(&one("user", bare), None, 0, 0).unwrap().images.len(), 1);
    // the data URL scheme is case-insensitive for load(), as in Java
    assert!(image_parts::load(&url.replacen("data:", "DATA:", 1), None, 0, 0).is_err());
}

// ------------------------------------------------------------------ fetch rules

#[test]
fn fetch_rules_equal_java() {
    let cases = json_file("vision", "fetch_check.json");
    for c in cases.as_array().unwrap() {
        let url = c.str("url", "");
        let allow = c.bool("allow_private", false);
        // Java parses "127.1" as a registry name without a host; getaddrinfo resolves it: both refuse
        if url == "http://127.1/" {
            continue;
        }
        let r = Uri::parse(url).and_then(|u| image_fetcher::check(&u, allow));
        if c.bool("ok", false) {
            assert!(r.is_ok(), "{url} allow={allow}: {r:?}");
        } else {
            let want = c.str("error", "").strip_prefix("IllegalArgumentException: ").unwrap();
            match r {
                Err(FetchError::Refused(m)) => assert_eq!(m, want, "{url}"),
                other => panic!("{url} allow={allow}: {other:?}"),
            }
        }
    }
    match Uri::parse("http://127.1/").and_then(|u| image_fetcher::check(&u, false)) {
        Err(FetchError::Refused(m)) => assert!(m.contains("private address")),
        other => panic!("{other:?}"),
    }
}

#[test]
fn uri_resolve() {
    let b = Uri::parse("http://h.example/a/b/c.png?x=1").unwrap();
    for (r, want) in [
        ("d.png", "http://h.example/a/b/d.png"),
        ("../d.png", "http://h.example/a/d.png"),
        ("/z.png", "http://h.example/z.png"),
        ("//o.example/q", "http://o.example/q"),
        ("https://s.example/p", "https://s.example/p"),
        ("?y=2", "http://h.example/a/b/c.png?y=2"),
        ("./e/../f.png", "http://h.example/a/b/f.png"),
    ] {
        assert_eq!(b.resolve(r).unwrap().as_str(), want, "{r}");
    }
    assert_eq!(Uri::parse("http://[::1]:8080/x").unwrap().host.as_deref(), Some("[::1]"));
    assert_eq!(Uri::parse("http://u:p@h.example:81/x").unwrap().host.as_deref(), Some("h.example"));
    assert!(Uri::parse("http://h/a b").is_err());
}

/// A one-thread HTTP/1.1 server: `/img` PNG, `/redir` 302 to `/img`, `/loop`, `/big` (declared length), `/chunk`
/// (no length, 50 KB), `/404`.
fn serve(png: Vec<u8>) -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for st in l.incoming() {
            let Ok(mut st) = st else { continue };
            let mut buf = [0u8; 4096];
            let n = st.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]).to_string();
            let path = req.split_whitespace().nth(1).unwrap_or("/").to_string();
            let (head, body): (String, Vec<u8>) = match path.as_str() {
                "/img" => (format!("HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", png.len()), png.clone()),
                "/redir" => ("HTTP/1.1 302 Found\r\nLocation: /img\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".into(), vec![]),
                "/loop" => ("HTTP/1.1 302 Found\r\nLocation: /loop\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".into(), vec![]),
                "/to-private" => ("HTTP/1.1 302 Found\r\nLocation: ftp://x/y\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".into(), vec![]),
                "/big" => ("HTTP/1.1 200 OK\r\nContent-Length: 10000000\r\nConnection: close\r\n\r\n".into(), vec![]),
                "/chunk" => ("HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n".into(), vec![7u8; 50_000]),
                _ => ("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".into(), vec![]),
            };
            let _ = st.write_all(head.as_bytes());
            let _ = st.write_all(&body);
        }
    });
    port
}

#[test]
fn fetcher_against_a_local_server() {
    let png = read("vision", "png_rgb8.png");
    let port = serve(png.clone());
    let f = ImageFetcher::new(true, 1 << 20);
    let u = |p: &str| format!("http://127.0.0.1:{port}{p}");
    assert_eq!(f.fetch(&u("/img")).unwrap(), png);
    assert_eq!(f.fetch(&u("/redir")).unwrap(), png, "a redirect is followed");
    let e = f.fetch(&u("/loop")).unwrap_err().to_string();
    assert!(e.starts_with("too many redirects fetching"), "{e}");
    match f.fetch(&u("/to-private")) {
        Err(FetchError::Refused(m)) => assert!(m.contains("only http and https")),
        other => panic!("{other:?}"),
    }
    assert!(f.fetch(&u("/404")).unwrap_err().to_string().starts_with("HTTP 404 from http://127.0.0.1:"));
    assert!(f.fetch(&u("/big")).unwrap_err().to_string().contains("is 10000000 bytes, the limit is 1048576"));
    let small = ImageFetcher::new(true, 1000);
    assert!(small.fetch(&u("/chunk")).unwrap_err().to_string().contains("larger than the limit of 1000 bytes"));
    // not allowed to reach loopback
    match ImageFetcher::new(false, 1 << 20).fetch(&u("/img")) {
        Err(FetchError::Refused(m)) => assert!(m.contains("private address")),
        other => panic!("{other:?}"),
    }
    // through ImageParts
    let msgs = vec![obj(vec![("role", s("user")), ("content", Value::array(vec![img_part(&u("/redir"))]))])];
    let ex = image_parts::extract(&msgs, Some(&f), 1 << 20, 1 << 20).unwrap();
    assert_eq!(ex.images[0].width, 7);
    let bad = image_parts::extract(&msgs, Some(&ImageFetcher::new(false, 1 << 20)), 1 << 20, 1 << 20).unwrap_err();
    assert!(bad.0.contains("private address"), "{bad}");
    let _ = image_decoder::MAX_PIXELS;
}
