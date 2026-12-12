//! Package F3 acceptance: re-expression of `GgufFileTest` (every value type, tensor geometry, alignment, split files,
//! malformed input), plus the tiny committed GGUF files and, when downloaded, the real files, compared with the
//! output of `xtask/py/gguf_dump.py` (committed in `fixtures/golden/gguf-dump/`).
mod common;

use common::gguf_writer::GgufWriter;
use common::*;
use jllm_base::json::Value;
use jllm_formats::codec;
use jllm_formats::gguf::{self, GgufFile, MetaValue};
use jllm_formats::{GgmlType, QTensor};
use std::path::Path;

fn seq(n: usize, seed: u8) -> Vec<u8> {
    (0..n).map(|i| (i as u8).wrapping_mul(7).wrapping_add(seed)).collect()
}

fn sample() -> GgufWriter {
    GgufWriter::new()
        .str("general.architecture", "qwen3")
        .u32("qwen3.block_count", 28)
        .i32("neg", -5)
        .u64("big", 1 << 40)
        .f32("qwen3.rope.freq_base", 1000000.0)
        .f64("d", 0.25)
        .bool("flag", true)
        .u8("u8", 200)
        .i16("i16", -300)
        .strings("tokens", &["a", "bé", "<|im_end|>"])
        .i32s("types", &[1, 3, 4])
        .f32s("scores", &[0.5, -1.5])
        .nested("nested", &[&[1, 2], &[3]])
        .tensor("blk.0.attn_q.weight", GgmlType::Q8_0, &[64, 3], seq(2 * 34 * 3, 1))
        .f32_tensor("blk.0.attn_norm.weight", &[4], &[1.0, 2.0, 3.0, 4.0])
        .tensor("rope", GgmlType::F16, &[8, 2, 2], seq(8 * 2 * 2 * 2, 9))
}

fn open_err(p: &Path) -> String {
    match GgufFile::open(p) {
        Ok(_) => panic!("{} opened", p.display()),
        Err(e) => e.to_string(),
    }
}

fn expect_fail(p: &Path, contains: &str, what: &str) {
    let m = open_err(p);
    assert!(m.contains(contains), "{what}: message '{m}' should contain '{contains}'");
}

fn expect_fail_bytes(bytes: &[u8], dir: &TempDir, contains: &str, what: &str) {
    let p = dir.join("bad.gguf");
    std::fs::write(&p, bytes).unwrap();
    expect_fail(&p, contains, what);
}

fn put_i64(b: &mut [u8], at: usize, v: i64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

fn put_i32(b: &mut [u8], at: usize, v: i32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

#[test]
fn round_trip_of_every_value_type() {
    let dir = TempDir::new("gguf-rt");
    let p = dir.join("a.gguf");
    sample().write(&p);
    let g = GgufFile::open(&p).unwrap();
    assert_eq!(g.version(), 3);
    assert_eq!(g.str("general.architecture", ""), "qwen3");
    assert_eq!(g.num("qwen3.block_count", 0), 28);
    assert_eq!(g.num("neg", 0), -5);
    assert_eq!(g.num("big", 0), 1 << 40);
    assert_eq!(g.dbl("qwen3.rope.freq_base", 0.0), 1000000.0);
    assert_eq!(g.dbl("d", 0.0), 0.25);
    assert!(g.bool("flag", false));
    assert_eq!(g.num("u8", 0), 200, "u8 is unsigned");
    assert_eq!(g.num("i16", 0), -300);
    assert_eq!(g.strings("tokens").unwrap(), ["a", "bé", "<|im_end|>"], "string array (utf-8)");
    assert_eq!(g.longs("types").unwrap(), [1, 3, 4]);
    assert_eq!(g.doubles("scores").unwrap(), [0.5, -1.5]);
    assert_eq!(
        g.get("nested"),
        Some(&MetaValue::Nested(vec![MetaValue::Ints(vec![1, 2]), MetaValue::Ints(vec![3])])),
        "nested arrays"
    );
    assert!(g.num("missing", 7) == 7 && g.str("missing", "x") == "x" && g.strings("flag").is_none(), "defaults");
    // a float read as a number is truncated, as Number.longValue() does; a bool is not a number
    assert_eq!(g.num("qwen3.rope.freq_base", 0), 1_000_000);
    assert_eq!(g.num("flag", -1), -1);

    let q = g.tensor("blk.0.attn_q.weight").unwrap();
    assert_eq!((q.ggml_type, q.cols(), q.rows(), q.size, q.row_bytes()), (GgmlType::Q8_0, 64, 3, 2 * 34 * 3, 68), "q8_0 geometry");
    assert_eq!(&g.data(q)[..], &seq(2 * 34 * 3, 1)[..], "tensor bytes");
    let r = g.tensor("rope").unwrap();
    assert!(r.rows() == 4 && r.cols() == 8 && r.elements() == 32, "3-d tensor: rows are the product of the outer dims");
    assert_eq!(&g.data(r)[..], &seq(64, 9)[..], "f16 tensor bytes");
    let n = g.data(g.tensor("blk.0.attn_norm.weight").unwrap());
    assert_eq!(f32::from_le_bytes(n[8..12].try_into().unwrap()), 3.0, "f32 tensor");
    assert!(g.tensors().len() == 3 && g.has_tensor("rope") && !g.has_tensor("nope"), "directory");
    let e = g.tensor("nope").unwrap_err().to_string();
    assert!(e.contains("nope") && e.contains("a.gguf"), "{e}");
    // metadata and tensors keep file order
    assert_eq!(g.metadata().keys().next().unwrap(), "general.architecture");
    assert_eq!(g.tensors().keys().collect::<Vec<_>>(), ["blk.0.attn_q.weight", "blk.0.attn_norm.weight", "rope"]);
    assert_eq!(g.byte_size(), std::fs::metadata(&p).unwrap().len());
    // tensor bytes stay valid after the GgufFile is gone
    let data = g.data(r);
    drop(g);
    assert_eq!(&data[..], &seq(64, 9)[..]);
}

#[test]
fn alignment_of_the_data_section() {
    let dir = TempDir::new("gguf-al");
    for a in [16u64, 64, 4096] {
        let p = dir.join(&format!("al{a}.gguf"));
        sample().u32("general.alignment", a as u32).alignment(a).write(&p);
        let g = GgufFile::open(&p).unwrap();
        assert_eq!(g.alignment(), a, "alignment {a}");
        let q = g.tensor("blk.0.attn_q.weight").unwrap();
        assert_eq!(q.offset % a, 0, "data offset aligned to {a}");
        assert_eq!(&g.data(q)[..], &seq(2 * 34 * 3, 1)[..], "bytes with alignment {a}");
        assert_eq!(&g.data(g.tensor("rope").unwrap())[..], &seq(64, 9)[..], "bytes (2) with alignment {a}");
    }
    let p = dir.join("badal.gguf");
    sample().u32("general.alignment", 48).write(&p);
    expect_fail(&p, "alignment", "non power of two alignment");
    sample().u32("general.alignment", 0).write(&p);
    expect_fail(&p, "alignment", "zero alignment");
}

#[test]
fn split_files() {
    let dir = TempDir::new("gguf-split");
    let (p1, p2) = (dir.join("m-00001-of-00002.gguf"), dir.join("m-00002-of-00002.gguf"));
    GgufWriter::new()
        .str("general.architecture", "llama")
        .u32("split.no", 0)
        .u32("split.count", 2)
        .tensor("a", GgmlType::Q4_0, &[32], seq(18, 3))
        .write(&p1);
    GgufWriter::new().u32("split.no", 1).u32("split.count", 2).tensor("b", GgmlType::Q4_0, &[64], seq(36, 5)).write(&p2);
    for open in [&p1, &p2] {
        let g = GgufFile::open(open).unwrap();
        let name = open.file_name().unwrap().to_string_lossy();
        assert!(g.tensors().len() == 2 && g.paths().len() == 2, "split: both parts via {name}");
        assert_eq!(g.str("general.architecture", ""), "llama", "split: metadata of part 1");
        assert_eq!(&g.data(g.tensor("a").unwrap())[..], &seq(18, 3)[..], "split: tensor of part 1");
        assert_eq!(&g.data(g.tensor("b").unwrap())[..], &seq(36, 5)[..], "split: tensor of part 2");
        assert_eq!(g.tensor("b").unwrap().part, 1);
        assert_eq!(g.mapping(1).len() as u64 + g.mapping(0).len() as u64, g.byte_size());
    }
    assert_eq!(
        gguf::split_names("m-00002-of-00003.gguf"),
        ["m-00001-of-00003.gguf", "m-00002-of-00003.gguf", "m-00003-of-00003.gguf"]
    );
    assert_eq!(gguf::split_names("plain.gguf"), ["plain.gguf"]);
    // a wrong split.no / split.count
    GgufWriter::new().u32("split.no", 5).u32("split.count", 2).tensor("b", GgmlType::Q4_0, &[64], seq(36, 5)).write(&p2);
    expect_fail(&p1, "split.no is 5 but the file name says part 2", "wrong split.no");
    GgufWriter::new().u32("split.no", 1).u32("split.count", 2).tensor("b", GgmlType::Q4_0, &[64], seq(36, 5)).write(&p2);
    GgufWriter::new()
        .str("general.architecture", "llama")
        .u32("split.no", 0)
        .u32("split.count", 3)
        .tensor("a", GgmlType::Q4_0, &[32], seq(18, 3))
        .write(&p1);
    expect_fail(&p1, "split.count is 3 but 2 files are named -of-00002", "wrong split.count");
    std::fs::remove_file(&p2).unwrap();
    expect_fail(&p1, "m-00002-of-00002.gguf is missing", "missing split part");
}

#[test]
fn malformed_input() {
    let dir = TempDir::new("gguf-bad");
    let good = sample().to_bytes();
    // every truncation fails with an error, never a panic
    let p = dir.join("trunc.gguf");
    let mut opened = vec![];
    let mut n = 0;
    while n < good.len() {
        std::fs::write(&p, &good[..n]).unwrap();
        if GgufFile::open(&p).is_ok() {
            opened.push(n);
        }
        n += if n < 400 { 1 } else { 7 };
    }
    assert!(opened.is_empty(), "no truncated prefix opens ({opened:?} did)");

    let mut m = good.clone();
    m[0] = b'X';
    expect_fail_bytes(&m, &dir, "not a GGUF file", "bad magic");
    let mut m = good.clone();
    m[4] = 1;
    expect_fail_bytes(&m, &dir, "version 1", "version 1");
    let mut m = good.clone();
    m[4] = 9;
    expect_fail_bytes(&m, &dir, "unsupported GGUF version", "version 9");
    let mut m = good.clone();
    put_i64(&mut m, 8, 1 << 50);
    expect_fail_bytes(&m, &dir, "implausible counts", "huge tensor count");
    let mut m = good.clone();
    put_i64(&mut m, 16, -1);
    expect_fail_bytes(&m, &dir, "invalid metadata count", "negative kv count");
    // version 2 files are read
    let mut m = good.clone();
    m[4] = 2;
    std::fs::write(&p, &m).unwrap();
    assert_eq!(GgufFile::open(&p).unwrap().version(), 2);

    // tensor directory violations, built with the writer
    expect_fail_bytes(
        &GgufWriter::new().tensor("t", GgmlType::Q8_0, &[33], seq(34, 0)).to_bytes(),
        &dir,
        "not a multiple",
        "row length not a multiple of the block size",
    );
    expect_fail_bytes(
        &GgufWriter::new().tensor("t", GgmlType::F32, &[i64::MAX / 2, 4], vec![]).to_bytes(),
        &dir,
        "overflows",
        "shape overflow",
    );
    expect_fail_bytes(&GgufWriter::new().tensor("t", GgmlType::F32, &[0], vec![]).to_bytes(), &dir, "non-positive", "zero dimension");
    expect_fail_bytes(
        &GgufWriter::new().f32_tensor("t", &[4], &[1.0, 2.0, 3.0, 4.0]).f32_tensor("t", &[4], &[0.0; 4]).to_bytes(),
        &dir,
        "duplicate tensor",
        "duplicate tensor",
    );
    expect_fail_bytes(&GgufWriter::new().u32("k", 1).u32("k", 2).to_bytes(), &dir, "duplicate metadata key", "duplicate key");
    expect_fail_bytes(
        &GgufWriter::new().tensor("t", GgmlType::F32, &[1, 2, 3, 4, 5], vec![0; 4 * 120]).to_bytes(),
        &dir,
        "5 dimensions",
        "too many dimensions",
    );
    // tensor data cut short: the last tensor extends beyond the file
    let full = GgufWriter::new().f32_tensor("t", &[64], &[0.0; 64]).to_bytes();
    expect_fail_bytes(&full[..full.len() - 4], &dir, "extends beyond the end", "tensor data truncated");
    // an offset that is not a multiple of the alignment: patch the offset of the second tensor
    let mut two = GgufWriter::new().f32_tensor("a", &[3], &[0.0; 3]).f32_tensor("b", &[3], &[0.0; 3]).to_bytes();
    // header: 24 + info a (8+1 name, 4 nd, 8 dim, 4 type, 8 offset) then info b: name at 24+33=57; offset field at 57+9+4+8+4
    put_i64(&mut two, 57 + 9 + 4 + 8 + 4, 12);
    expect_fail_bytes(&two, &dir, "alignment", "misaligned tensor offset");
    // overlapping tensors: the second tensor placed on top of the first
    let mut two = GgufWriter::new().f32_tensor("a", &[16], &[0.0; 16]).f32_tensor("b", &[16], &[0.0; 16]).to_bytes();
    put_i64(&mut two, 24 + 9 + 4 + 8 + 4 + 8 + 9 + 4 + 8 + 4, 32);
    expect_fail_bytes(&two, &dir, "overlap", "overlapping tensors");
    // metadata: array length larger than the file, string length larger than the file
    let mut arr = GgufWriter::new().strings("t", &["x"]).to_bytes();
    put_i64(&mut arr, 24 + 9 + 4 + 4, 1 << 40);
    expect_fail_bytes(&arr, &dir, "claims", "array length beyond the file");
    let mut st = GgufWriter::new().str("t", "xy").to_bytes();
    put_i64(&mut st, 24 + 9 + 4, 1 << 40);
    expect_fail_bytes(&st, &dir, "truncated header", "string length beyond the file");
    // unknown metadata value type and unknown ggml type
    let mut ty = GgufWriter::new().u32("k", 1).to_bytes();
    put_i32(&mut ty, 24 + 9, 99);
    expect_fail_bytes(&ty, &dir, "unknown value type", "unknown value type");
    let mut gt = GgufWriter::new().f32_tensor("a", &[4], &[0.0; 4]).to_bytes();
    put_i32(&mut gt, 24 + 9 + 4 + 8, 777);
    expect_fail_bytes(&gt, &dir, "unknown ggml type id 777", "unknown tensor type");
    // a bool that is neither 0 nor 1, an array of an unknown element type, arrays nested too deeply
    let mut b = GgufWriter::new().bool("k", true).to_bytes();
    b[24 + 9 + 4] = 2;
    expect_fail_bytes(&b, &dir, "is a bool with value 2", "bad bool");
    let mut a = GgufWriter::new().i32s("k", &[1]).to_bytes();
    put_i32(&mut a, 24 + 9 + 4, 99);
    expect_fail_bytes(&a, &dir, "array of unknown type 99", "unknown array element type");
    expect_fail(&dir.join("absent.gguf"), "no such GGUF file", "missing file");
}

/// Compares an opened file with a dump of `xtask/py/gguf_dump.py`.
fn check_against_dump(g: &GgufFile, dump: &Value, what: &str) {
    let md = dump.map("metadata").unwrap();
    let keys: Vec<&String> = md.keys().filter(|k| !k.starts_with("GGUF.")).collect();
    assert_eq!(g.metadata().keys().collect::<Vec<_>>(), keys, "{what}: metadata keys and their order");
    assert_eq!(g.version() as i64, md["GGUF.version"].as_i64().unwrap(), "{what}: version");
    assert_eq!(g.tensors().len() as i64, md["GGUF.tensor_count"].as_i64().unwrap(), "{what}: tensor count");
    assert_eq!(g.metadata().len() as i64, md["GGUF.kv_count"].as_i64().unwrap(), "{what}: kv count");
    for k in keys {
        let (mine, theirs) = (&g.metadata()[k], &md[k]);
        match (mine, theirs) {
            (MetaValue::Int(a), Value::Long(b)) => assert_eq!(a, b, "{what}: {k}"),
            (MetaValue::Int(a), Value::Double(b)) => assert_eq!(*a as u64 as f64, *b, "{what}: {k} (u64 above i64::MAX)"),
            (MetaValue::Float(a), Value::Double(b)) => assert_eq!(a, b, "{what}: {k}"),
            (MetaValue::Float(a), Value::Long(b)) => assert_eq!(*a, *b as f64, "{what}: {k}"),
            (MetaValue::Bool(a), Value::Bool(b)) => assert_eq!(a, b, "{what}: {k}"),
            (MetaValue::Str(a), Value::Str(b)) => assert_eq!(a, b, "{what}: {k}"),
            (arr, Value::Object(o)) => {
                assert_eq!(arr.array_len().unwrap() as i64, o["array_len"].as_i64().unwrap(), "{what}: {k} length");
                let items = o["items"].as_array().unwrap();
                for (i, item) in items.iter().enumerate() {
                    match (arr, item) {
                        (MetaValue::Strings(a), Value::Str(b)) => assert_eq!(&a[i], b, "{what}: {k}[{i}]"),
                        (MetaValue::Ints(a), Value::Long(b)) => assert_eq!(&a[i], b, "{what}: {k}[{i}]"),
                        (MetaValue::Floats(a), Value::Double(b)) => assert_eq!(&a[i], b, "{what}: {k}[{i}]"),
                        (MetaValue::Floats(a), Value::Long(b)) => assert_eq!(a[i], *b as f64, "{what}: {k}[{i}]"),
                        (MetaValue::Bools(a), Value::Bool(b)) => assert_eq!(&a[i], b, "{what}: {k}[{i}]"),
                        other => panic!("{what}: {k}[{i}]: {other:?}"),
                    }
                }
            }
            other => panic!("{what}: {k}: {other:?}"),
        }
    }
    let ts = dump.list("tensors").unwrap();
    assert_eq!(g.tensors().len(), ts.len(), "{what}: tensors");
    for (t, d) in g.tensors().values().zip(ts) {
        assert_eq!(t.name, d.str("name", ""), "{what}: tensor order");
        assert_eq!(t.ggml_type.name(), d.str("type", ""), "{what}: {} type", t.name);
        let shape: Vec<u64> = d.list("shape").unwrap().iter().map(|v| v.as_i64().unwrap() as u64).collect();
        assert_eq!(t.dims, shape, "{what}: {} shape", t.name);
        assert_eq!(t.elements() as i64, d.num("n_elements", -1), "{what}: {} elements", t.name);
        assert_eq!(t.size as i64, d.num("n_bytes", -1), "{what}: {} bytes", t.name);
        assert_eq!(t.offset as i64, d.num("data_offset", -1), "{what}: {} data offset", t.name);
    }
}

/// Every matrix of a file can be wrapped as a `QTensor` (sizes agree with the block geometry) and dequantized.
fn check_tensors_usable(g: &GgufFile, rows_to_decode: usize) {
    let mut n = 0;
    for t in g.tensors().values() {
        assert!(t.offset as usize + t.size as usize <= g.mapping(t.part).len());
        let data = g.data(t);
        assert_eq!(data.len() as u64, t.size);
        let (cols, rows) = (t.cols() as usize, t.rows() as usize);
        let rb = t.row_bytes() as usize;
        assert_eq!(rb * rows, data.len(), "{}: rows x row bytes", t.name);
        if let Some(q) = codec::native_type(t.ggml_type) {
            let qt = QTensor::mapped(q, rows, cols, data.clone()).unwrap_or_else(|e| panic!("{}: {e}", t.name));
            let mut row = vec![0f32; cols];
            for r in 0..rows.min(rows_to_decode) {
                qt.dequantize_row(r, &mut row);
                assert!(row.iter().all(|v| v.is_finite()), "{} row {r}", t.name);
            }
            n += 1;
        } else if codec::can_dequantize(t.ggml_type) {
            let mut row = vec![0f32; cols];
            codec::dequantize_row(t.ggml_type, &data, cols, &mut row).unwrap();
            n += 1;
        }
    }
    assert!(n > 0);
}

#[test]
fn tiny_models_match_the_python_dump() {
    let dir = golden().join("tiny");
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "gguf"))
        .collect();
    names.sort();
    assert_eq!(names.len(), 9);
    for p in names {
        let stem = p.file_stem().unwrap().to_string_lossy().into_owned();
        let g = GgufFile::open(&p).unwrap();
        let dump = read_json(&golden().join("gguf-dump").join(format!("{stem}.json")));
        check_against_dump(&g, &dump, &stem);
        check_tensors_usable(&g, usize::MAX);
        assert_eq!(g.str("general.architecture", ""), "qwen3");
        assert_eq!(g.num("qwen3.block_count", 0), 2);
        assert_eq!(g.strings("tokenizer.ggml.tokens").unwrap().len(), 256);
        assert_eq!(g.longs("tokenizer.ggml.token_type").unwrap().len(), 256);
        eprintln!("ok {stem}: {} tensors", g.tensors().len());
    }
}

/// The dumps are not stale: regenerate one with the Python tool when `python3` and `gguf` are installed.
#[test]
fn tiny_dump_is_current_when_python_is_available() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let file = golden().join("tiny/tiny-qwen3-q5_1.gguf");
    let out = std::process::Command::new("python3")
        .current_dir(&root)
        .args(["-I", "xtask/py/gguf_dump.py"])
        .arg(&file)
        .output();
    let Ok(out) = out else {
        eprintln!("SKIP: python3 is not available");
        return;
    };
    if !out.status.success() {
        eprintln!("SKIP: gguf_dump.py failed (the `gguf` package is not installed?)");
        return;
    }
    let live = jllm_base::json::parse(std::str::from_utf8(&out.stdout).unwrap()).unwrap();
    let g = GgufFile::open(&file).unwrap();
    check_against_dump(&g, &live, "live dump of tiny-qwen3-q5_1");
}

#[test]
fn real_models_match_the_python_dump() {
    let mut checked = 0;
    for name in ["Qwen3-0.6B-Q8_0", "Qwen3-0.6B-Q4_0", "Qwen3-0.6B-Q4_K_M", "Qwen3-0.6B-Q6_K"] {
        let Some(path) = require_model(&format!("{name}.gguf")) else { continue };
        let g = GgufFile::open(&path).unwrap();
        let dump = read_json(&golden().join("gguf-dump").join(format!("{name}.json")));
        check_against_dump(&g, &dump, name);
        // the whole tokenizer is there
        assert_eq!(g.strings("tokenizer.ggml.tokens").unwrap().len(), 151936);
        assert_eq!(g.num("qwen3.block_count", 0), 28);
        // the last tensor ends at the end of the file
        let end = g.tensors().values().map(|t| t.offset + t.size).max().unwrap();
        assert_eq!(end, g.byte_size(), "{name}: tensors fill the file");
        check_tensors_usable(&g, 2);
        checked += 1;
    }
    eprintln!("{checked} real model files compared");
}
