//! `KvDtype`, `KvQ4` and `KvSparse` against what the Java classes (compiled with Java 21, copies of the three files)
//! printed for random and edge-case inputs: `fixtures/model/kv/kv_cases.txt`. Bit-exact.
//!
//! Lines: `Q4 <32 floats> | <16 nibble bytes> | <scale half> | <32 dequantized floats>`, `ROT <head_dim> <block>
//! <divisor> | <in> | <out>` (the Walsh-Hadamard rotation), `Q8 <x> <scale> <byte>`, `ROW <dtype> <width> <heads>
//! <row_bytes> <row_stride> <bytes> <name>`, `PARSE [<text>] <result or ERROR message>`, `SPARSE ...`.

use jllm_kv::q4;
use jllm_kv::{KvDtype, KvSparse};
use std::path::PathBuf;

fn hexf(s: &str) -> f32 {
    f32::from_bits(u32::from_str_radix(s, 16).unwrap())
}

fn floats(s: &str) -> Vec<f32> {
    s.split_whitespace().map(hexf).collect()
}

fn dtype(name: &str) -> KvDtype {
    KvDtype::ALL.into_iter().find(|d| d.name() == name).unwrap()
}

#[test]
fn matches_java() {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/model/kv/kv_cases.txt");
    let text = std::fs::read_to_string(p).unwrap();
    let mut counts = std::collections::BTreeMap::<&str, usize>::new();
    for line in text.lines() {
        let (tag, rest) = line.split_once(' ').unwrap();
        *counts.entry(tag).or_default() += 1;
        match tag {
            "Q4" => {
                let parts: Vec<&str> = rest.split('|').collect();
                let x = floats(parts[0]);
                let nib_want: Vec<u8> = parts[1].split_whitespace().map(|b| u8::from_str_radix(b, 16).unwrap()).collect();
                let sc_want = u16::from_str_radix(parts[2].trim(), 16).unwrap();
                let back_want = floats(parts[3]);
                let (mut nib, mut sc, mut back) = ([0u8; 16], [0u16; 1], [0f32; 32]);
                q4::quantize(&x, 0, 32, &mut nib, 0, &mut sc, 0);
                q4::dequantize(&nib, 0, &sc, 0, 32, &mut back, 0);
                assert_eq!(nib.to_vec(), nib_want, "{line}");
                assert_eq!(sc[0], sc_want, "{line}");
                assert!(back.iter().zip(&back_want).all(|(a, b)| a.to_bits() == b.to_bits()), "{line}");
            }
            "ROT" => {
                let parts: Vec<&str> = rest.split('|').collect();
                let head: Vec<usize> = parts[0].split_whitespace().map(|n| n.parse().unwrap()).collect();
                let mut x = floats(parts[1]);
                let want = floats(parts[2]);
                assert_eq!((q4::block(head[0]), q4::scale_divisor(head[0])), (head[1], head[2]));
                q4::rotate(&mut x, 0, head[0]);
                assert!(x.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "{line}");
            }
            "Q8" => {
                let t: Vec<&str> = rest.split_whitespace().collect();
                assert_eq!(KvDtype::q8(hexf(t[0]), hexf(t[1])), t[2].parse::<i8>().unwrap(), "{line}");
            }
            "ROW" => {
                let t: Vec<&str> = rest.split_whitespace().collect();
                let d = dtype(t[0]);
                let (w, h): (usize, usize) = (t[1].parse().unwrap(), t[2].parse().unwrap());
                assert_eq!(d.row_bytes(w, h), t[3].parse::<usize>().unwrap(), "{line}");
                assert_eq!(d.row_stride(w, h), t[4].parse::<usize>().unwrap(), "{line}");
                assert_eq!(d.bytes(), t[5].parse::<usize>().unwrap());
                assert_eq!(d.to_string(), t[6]);
            }
            "PARSE" => {
                let close = rest.find("] ").unwrap();
                let input = &rest[1..close];
                let result = rest[close + 2..].rsplit("PARSE ").next().unwrap();
                let got = match KvDtype::parse(input) {
                    Ok(d) => d.to_string(),
                    Err(e) => format!("[{input}] ERROR {e}"),
                };
                if got.contains("ERROR") {
                    assert!(result.ends_with(&got[got.find("ERROR").unwrap()..]), "{line} vs {got}");
                } else {
                    assert_eq!(result, got, "{line}");
                }
            }
            "SPARSE" => {
                let t: Vec<&str> = rest.split_whitespace().collect();
                let k = KvSparse::new(true, 10, 20, 100, 3).unwrap();
                let b: i32 = t[0].parse().unwrap();
                let want: Vec<i32> = t[1..4].iter().map(|n| n.parse().unwrap()).collect();
                assert_eq!([k.sink_blocks(b), k.window_blocks(b), k.budget(b)].to_vec(), want, "{line}");
                assert_eq!(format!("{}{}", k.layer(2), k.layer(3)), t[4]);
            }
            other => panic!("unknown tag {other}"),
        }
    }
    println!("{counts:?}");
    assert!(counts["Q4"] == 300 && counts["ROT"] == 18 && counts["Q8"] == 400 && counts["ROW"] == 20);
}
