//! Bit-exact dequantization against golden data (docs/30 §30.9.4 F2 acceptance: "dequantized rows bit-exact").
//!
//! * `fixtures/golden/dequant/*`: rows of real model files (Q8_0, Q4_0, Q4_1, Q4_K, Q6_K) from the `gguf` Python
//!   package; needs the files of `fixtures/cache/models` and skips with a message without them.
//! * `fixtures/golden/dequant-extra/*`: every block type from random and quantized block bytes (small committed files,
//!   `xtask/py/make_dequant_extra.py`), also checked against the Java `Ggml` code by `xtask/java/GenQuantGolden.java`.
mod common;

use common::*;
use jllm_formats::codec;
use jllm_formats::{Bytes, GgmlType, GgufFile, QTensor, QType};

fn ggml_type_of(name: &str) -> GgmlType {
    GgmlType::from_name(name).unwrap_or_else(|| panic!("unknown type {name}"))
}

#[test]
fn dequant_extra_every_type_bit_exact() {
    let dir = golden().join("dequant-extra");
    let index = read_json(&dir.join("index.json"));
    let entries = index.as_object().unwrap();
    assert!(entries.len() >= 20, "{} entries", entries.len());
    let mut types = std::collections::BTreeSet::new();
    for (name, e) in entries {
        let t = ggml_type_of(e.str("type", ""));
        let rows = e.num("rows", 0) as usize;
        let cols = e.num("cols", 0) as usize;
        let bin = std::fs::read(dir.join(e.str("bin", ""))).unwrap();
        let want = read_f32(&dir.join(e.str("f32", "")));
        assert_eq!(want.len(), rows * cols, "{name}");
        let row_bytes = t.row_bytes(cols as u64) as usize;
        assert_eq!(bin.len(), rows * row_bytes, "{name}");
        // 1. the GGUF codec (GgmlCodec.dequantizeRow)
        let mut got = vec![0f32; rows * cols];
        for r in 0..rows {
            codec::dequantize_row(t, &bin[r * row_bytes..], cols, &mut got[r * cols..(r + 1) * cols]).unwrap();
        }
        if let Some((i, a, b)) = first_diff(&got, &want) {
            panic!("{name} ({t}) codec: element {i}: got {a} ({:#x}), want {b} ({:#x})", a.to_bits(), b.to_bits());
        }
        // 2. the QTensor view (QTensor.dequantizeRow), for the types that have a QType
        if let Some(q) = codec::native_type(t) {
            let tensor = QTensor::mapped(q, rows, cols, Bytes::from_vec(bin.clone())).unwrap();
            let mut got = vec![0f32; cols];
            for r in 0..rows {
                tensor.dequantize_row(r, &mut got);
                if let Some((i, a, b)) = first_diff(&got, &want[r * cols..(r + 1) * cols]) {
                    panic!("{name} ({q}) QTensor row {r}: element {i}: got {a}, want {b}");
                }
            }
            types.insert(q);
        }
        eprintln!("ok {name}");
    }
    // all 15 block types were exercised through QTensor (Q4_0G and Q8_0G stand for the ggml Q4_0 / Q8_0)
    let mut want = QType::ALL.to_vec();
    want.retain(|t| !matches!(t, QType::Q4_0 | QType::Q8_0));
    let got: Vec<QType> = types.into_iter().collect();
    for t in want {
        assert!(got.contains(&t), "{t} was not tested");
    }
}

/// Rows of the real files against `fixtures/golden/dequant/<model>/<tensor>.f32`.
#[test]
fn real_file_rows_bit_exact() {
    let root = golden().join("dequant");
    let mut checked = 0;
    let mut types = std::collections::BTreeSet::new();
    for (dir, file) in [
        ("Qwen3-0.6B-Q8_0", "Qwen3-0.6B-Q8_0.gguf"),
        ("Qwen3-0.6B-Q4_0", "Qwen3-0.6B-Q4_0.gguf"),
        ("Qwen3-0.6B-Q4_K_M", "Qwen3-0.6B-Q4_K_M.gguf"),
        ("Qwen3-0.6B-Q6_K", "Qwen3-0.6B-Q6_K.gguf"),
    ] {
        let Some(path) = require_model(file) else { continue };
        let g = GgufFile::open(&path).unwrap();
        let index = read_json(&root.join(dir).join("index.json"));
        for (name, e) in index.as_object().unwrap() {
            let t = g.tensor(name).unwrap();
            let rows = e.num("rows", 0) as usize;
            let cols = e.num("row_len", 0) as usize;
            assert_eq!(t.cols() as usize, cols, "{name}");
            assert_eq!(t.ggml_type.name(), e.str("type", ""), "{name}");
            let want = read_f32(&root.join(dir).join(e.str("file", "")));
            assert_eq!(want.len(), rows * cols);
            let data = g.data(t);
            let rb = t.row_bytes() as usize;
            let mut got = vec![0f32; rows * cols];
            for r in 0..rows {
                codec::dequantize_row(t.ggml_type, &data[r * rb..], cols, &mut got[r * cols..(r + 1) * cols]).unwrap();
            }
            if let Some((i, a, b)) = first_diff(&got, &want) {
                panic!("{dir}/{name} ({}): element {i}: got {a}, want {b}", t.ggml_type);
            }
            // and through a QTensor view of the whole tensor
            if let Some(q) = codec::native_type(t.ggml_type) {
                let qt = QTensor::mapped(q, t.rows() as usize, cols, data.clone()).unwrap();
                let mut row = vec![0f32; cols];
                for r in 0..rows {
                    qt.dequantize_row(r, &mut row);
                    assert_eq!(first_diff(&row, &want[r * cols..(r + 1) * cols]), None, "{dir}/{name} QTensor row {r}");
                }
            }
            types.insert(t.ggml_type);
            checked += 1;
        }
    }
    if checked > 0 {
        eprintln!("{checked} real-file tensors dequantized bit-exactly, types {types:?}");
        for t in [GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q4_1, GgmlType::Q4_K, GgmlType::Q6_K] {
            assert!(types.contains(&t) || checked < 20, "{t} not covered");
        }
    }
}

/// Not a check: prints how fast the reference dequantizers run on the real files (`cargo test --release -- --ignored
/// --nocapture dequant_speed`). They are the scalar reference path, the kernels of `jllm-cpu` come later.
#[test]
#[ignore]
fn dequant_speed() {
    for file in ["Qwen3-0.6B-Q8_0.gguf", "Qwen3-0.6B-Q4_0.gguf", "Qwen3-0.6B-Q4_K_M.gguf", "Qwen3-0.6B-Q6_K.gguf"] {
        let Some(path) = require_model(file) else { continue };
        let g = GgufFile::open(&path).unwrap();
        let t0 = std::time::Instant::now();
        let (mut weights, mut sink) = (0u64, 0f32);
        for t in g.tensors().values().filter(|t| t.dims.len() == 2) {
            let data = g.data(t);
            let (cols, rb) = (t.cols() as usize, t.row_bytes() as usize);
            let mut row = vec![0f32; cols];
            for r in 0..t.rows() as usize {
                codec::dequantize_row(t.ggml_type, &data[r * rb..], cols, &mut row).unwrap();
                sink += row[0];
                weights += cols as u64;
            }
        }
        let s = t0.elapsed().as_secs_f64();
        eprintln!("{file}: {:.0} M weights in {s:.2} s = {:.0} M weights/s (sink {sink})", weights as f64 / 1e6, weights as f64 / 1e6 / s);
    }
}
