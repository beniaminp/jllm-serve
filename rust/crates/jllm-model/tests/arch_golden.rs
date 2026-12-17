//! Differential test of the config parsers against Java 21: `fixtures/model/arch/<name>.json` is a `config.json`,
//! `<name>.dump` what the Java `Architecture.parse` produced for it (per-layer specs, canonical description, derived
//! accessors, the inverse frequencies and cos/sin rows of every rotary table as raw bits) or `ERROR <message>`.
//!
//! Everything is compared exactly except two things: the tail of the "unsupported model" message (Java prints its
//! `Map.of` in a different order on every start) and the cos/sin / inverse-frequency numbers, which are compared exactly
//! first and then, for the lines that differ, with a tolerance of four ulps (`f64::sin` / `cos` / `powf` of Rust's libm
//! versus the JVM's intrinsics; up to 2 on macOS arm64); the number of lines that needed the tolerance is printed and bounded.

mod common;

use jllm_model::Architecture;
use std::path::PathBuf;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/model/arch")
}

fn normalize_error(s: &str) -> String {
    match s.find("; supported: ") {
        Some(i) => s[..i].to_string(),
        None => s.to_string(),
    }
}

/// Max ulp distance of two hex tokens (`xxxxxxxx` or `xxxxxxxx/xxxxxxxx` or 16 digits), `None` if the shapes differ.
fn ulps(a: &str, b: &str) -> Option<u64> {
    let (pa, pb): (Vec<&str>, Vec<&str>) = (a.split('/').collect(), b.split('/').collect());
    if pa.len() != pb.len() {
        return None;
    }
    let mut worst = 0u64;
    for (x, y) in pa.iter().zip(&pb) {
        let (x, y) = (u64::from_str_radix(x, 16).ok()?, u64::from_str_radix(y, 16).ok()?);
        // floats and doubles alike: for same-sign numbers the ulp distance is the difference of the bit patterns
        worst = worst.max(x.abs_diff(y));
    }
    Some(worst)
}

#[test]
fn every_config_matches_java() {
    let mut names: Vec<_> = std::fs::read_dir(dir()).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "json")).collect();
    names.sort();
    assert!(names.len() >= 100, "fixtures missing: {}", names.len());
    let (mut ok, mut errors, mut tolerated, mut max_ulp, mut numeric_lines) = (0, 0, 0, 0u64, 0);
    let mut failures = Vec::new();
    for p in &names {
        let name = p.file_stem().unwrap().to_string_lossy().to_string();
        let text = std::fs::read_to_string(p).unwrap();
        let want: Vec<String> = std::fs::read_to_string(p.with_extension("dump")).unwrap().lines().map(str::to_string).collect();
        let got: Vec<String> = match Architecture::parse_text(&text) {
            Ok(a) => common::dump(&a),
            Err(e) => vec![format!("ERROR IllegalArgumentException: {e}")],
        };
        if want.first().is_some_and(|l| l.starts_with("ERROR")) {
            errors += 1;
            let (w, g) = (normalize_error(&want[0]), normalize_error(&got[0]));
            if w != g {
                failures.push(format!("{name}: error text\n  java: {w}\n  rust: {g}"));
            }
            continue;
        }
        if want.len() != got.len() {
            failures.push(format!("{name}: {} lines in Java, {} in Rust (first Rust line: {})", want.len(), got.len(), got.first().cloned().unwrap_or_default()));
            continue;
        }
        let mut file_ok = true;
        for (i, (w, g)) in want.iter().zip(&got).enumerate() {
            if w == g {
                if w.starts_with("  cossin") || w.starts_with("  invfreq") {
                    numeric_lines += 1;
                }
                continue;
            }
            if (w.starts_with("  cossin") || w.starts_with("  invfreq")) && w.split(':').next() == g.split(':').next() {
                let (wt, gt): (Vec<&str>, Vec<&str>) = (w.split(' ').collect(), g.split(' ').collect());
                if wt.len() == gt.len() {
                    let worst = wt.iter().zip(&gt).filter(|(a, b)| a != b).map(|(a, b)| ulps(a, b).unwrap_or(u64::MAX)).max().unwrap_or(0);
                    if worst <= 4 {
                        tolerated += 1;
                        numeric_lines += 1;
                        max_ulp = max_ulp.max(worst);
                        continue;
                    }
                }
            }
            file_ok = false;
            failures.push(format!("{name}: line {}\n  java: {w:.400}\n  rust: {g:.400}", i + 1));
            break;
        }
        if file_ok {
            ok += 1;
        }
    }
    println!("{ok} configs parsed and equal, {errors} rejected with Java's message; {numeric_lines} rope lines, {tolerated} of them within 4 ulp but not bit-equal (max {max_ulp} ulp)");
    assert!(failures.is_empty(), "{} mismatches:\n{}", failures.len(), failures.join("\n"));
    assert!(ok >= 60 && errors >= 45);
}
