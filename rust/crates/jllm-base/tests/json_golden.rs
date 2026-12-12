//! Differential tests against the Java `Json` class: the fixtures in `rust/fixtures/json/` were produced by the
//! Java 21 build (`Json.parse` / `Json.write`, `Double.toString`, `Float.toString`, `Character.digit`).

use jllm_base::{javafmt, json};
use std::path::PathBuf;

fn fixture(name: &str) -> String {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/json")
        .join(name);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn unhex(s: &str) -> String {
    let b: Vec<u8> = (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect();
    String::from_utf8(b).unwrap()
}

#[test]
fn number_formatting_matches_java() {
    let (mut nd, mut nf) = (0, 0);
    for line in fixture("double_tostring.tsv").lines() {
        let mut it = line.split('\t');
        let (kind, bits, expect) = (it.next().unwrap(), it.next().unwrap(), it.next().unwrap());
        match kind {
            "d" => {
                let x = f64::from_bits(u64::from_str_radix(bits, 16).unwrap());
                assert_eq!(javafmt::double_to_string(x), expect, "double bits {bits}");
                nd += 1;
            }
            _ => {
                let x = f32::from_bits(u32::from_str_radix(bits, 16).unwrap());
                assert_eq!(javafmt::float_to_string(x), expect, "float bits {bits}");
                nf += 1;
            }
        }
    }
    assert!(nd > 10000 && nf > 7000, "{nd} {nf}");
}

#[test]
fn parse_and_write_match_java() {
    let (mut ok, mut bad) = (0, 0);
    for line in fixture("cases.tsv").lines() {
        let mut it = line.split('\t');
        let input = unhex(it.next().unwrap());
        let (kind, expect) = (it.next().unwrap(), unhex(it.next().unwrap()));
        match (kind, json::parse(&input)) {
            ("OK", Ok(v)) => {
                assert_eq!(json::write(&v), expect, "input {input:?}");
                ok += 1;
            }
            ("ERR", Err(e)) => {
                assert_eq!(e.to_string(), expect, "input {input:?}");
                bad += 1;
            }
            (k, r) => panic!("input {input:?}: Java says {k} ({expect}), Rust gave {r:?}"),
        }
    }
    assert!(ok > 500 && bad > 500, "{ok} {bad}");
}

#[test]
fn digit16_matches_java_for_the_whole_bmp() {
    let mut expect = std::collections::HashMap::new();
    for line in fixture("bmp_digit16.tsv").lines() {
        let (c, d) = line.split_once('\t').unwrap();
        expect.insert(
            u32::from_str_radix(c, 16).unwrap(),
            d.parse::<u32>().unwrap(),
        );
    }
    for u in 0..0x10000u32 {
        if let Some(c) = char::from_u32(u) {
            assert_eq!(javafmt::digit16(c), expect.get(&u).copied(), "U+{u:04X}");
        }
    }
}
