//! Package F1b acceptance: the safetensors reader against a tiny file written by hand with numpy
//! (`xtask/py/make_safetensors.py`), the FP8 decoders against independent reference decoders (`QuantFormatsTest.fp8Codes`),
//! and the header validation of `SafeTensors.java`.
mod common;

use common::*;
use jllm_base::Error;
use jllm_base::json::Value;
use jllm_formats::safetensors::{self, DType, SafeTensors, Tensor, TensorReader};
use jllm_formats::{Bytes, SafeTensors as St};
use std::sync::Arc;

fn st_dir() -> std::path::PathBuf {
    golden().join("safetensors")
}

fn expect_value(v: &Value) -> f32 {
    match v {
        Value::Str(s) if s == "inf" => f32::INFINITY,
        Value::Str(s) if s == "-inf" => f32::NEG_INFINITY,
        Value::Str(s) if s == "nan" => f32::NAN,
        Value::Long(n) => *n as f32,
        Value::Double(d) => *d as f32,
        other => panic!("{other:?}"),
    }
}

#[test]
fn tiny_file_values_match_numpy() {
    let st = SafeTensors::open(&st_dir().join("tiny.safetensors")).unwrap();
    let expected = read_json(&st_dir().join("expected.json"));
    assert_eq!(st.tensors().len(), 9);
    assert_eq!(st.metadata().get("format").map(String::as_str), Some("pt"));
    assert_eq!(st.metadata().get("note").map(String::as_str), Some("tiny fixture"));
    assert!(!st.tensors().contains_key("__metadata__"));
    assert_eq!(st.tensors().keys().next().unwrap(), "w_f32", "header order is kept");
    let shapes = expected.map("_shapes").unwrap();
    for (name, shape) in shapes {
        let t = st.get(name).unwrap();
        let want: Vec<i64> = shape.as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
        assert_eq!(t.shape, want, "{name} shape");
    }
    let dtypes = [
        ("w_f32", DType::F32),
        ("w_f16", DType::F16),
        ("w_bf16", DType::BF16),
        ("w_f64", DType::F64),
        ("w_i32", DType::I32),
        ("w_e4m3", DType::F8_E4M3),
        ("w_e5m2", DType::F8_E5M2),
        ("scalar", DType::F32),
        ("empty", DType::F32),
    ];
    for (name, dt) in dtypes {
        assert_eq!(st.get(name).unwrap().dtype, dt, "{name}");
    }
    for (name, want) in expected.as_object().unwrap() {
        if name == "_shapes" {
            continue;
        }
        let t = st.get(name).unwrap();
        let got = t.to_float_vec().unwrap();
        let want: Vec<f32> = want.as_array().unwrap().iter().map(expect_value).collect();
        assert_eq!(got.len(), want.len(), "{name}");
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()), "{name}[{i}]: got {g}, numpy {w}");
        }
    }
    assert_eq!(st.get("scalar").unwrap().numel(), 1);
    assert_eq!(st.get("empty").unwrap().numel(), 0);
    assert_eq!(st.get("w_f32").unwrap().dim(1), 3);
    // a slice that starts mid-row
    let mut part = [0f32; 3];
    st.get("w_f32").unwrap().to_float(2, &mut part).unwrap();
    assert_eq!(part[0], 3.0);
    assert_eq!(part[1], 0.1f32);
    // dtypes that are not floats, ranges outside the tensor, unknown names
    assert!(matches!(st.get("w_i32").unwrap().to_float_vec(), Err(Error::Unsupported(m)) if m.contains("I32") && m.contains("w_i32")));
    assert!(st.get("w_f32").unwrap().to_float(5, &mut [0f32; 2]).is_err());
    assert!(st.get("w_f32").unwrap().to_float(usize::MAX, &mut [0f32; 2]).is_err());
    assert_eq!(st.get("nope").unwrap_err().to_string(), "tensor not found: nope");
    assert!(st.has("w_f16") && !st.has("nope"));
}

#[test]
fn sharded_directory_via_the_index() {
    let dir = st_dir().join("sharded");
    let map = safetensors::read_weight_map(&dir.join("model.safetensors.index.json")).unwrap();
    assert_eq!(map.len(), 3);
    assert_eq!(map["layers.1.c"], "model-00002-of-00002.safetensors");
    assert_eq!(map.keys().collect::<Vec<_>>(), ["layers.0.a", "layers.0.b", "layers.1.c"]);
    let st = SafeTensors::open(&dir).unwrap();
    assert_eq!(st.tensors().len(), 3);
    assert_eq!(st.get("layers.0.a").unwrap().to_float_vec().unwrap(), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(st.get("layers.0.b").unwrap().to_float_vec().unwrap(), [-1.0, -0.5, 0.0, 0.5]);
    assert_eq!(st.get("layers.1.c").unwrap().to_float_vec().unwrap(), [7.0, 8.0]);
    // an index that names a path outside the directory is refused
    let e = SafeTensors::open(&st_dir().join("bad-index")).err().unwrap().to_string();
    assert!(e.contains("invalid shard file name ../tiny.safetensors for x"), "{e}");
}

#[test]
fn directory_without_an_index_reads_every_file_sorted() {
    let t = TempDir::new("st-dir");
    let bytes = std::fs::read(st_dir().join("sharded/model-00002-of-00002.safetensors")).unwrap();
    let other = std::fs::read(st_dir().join("sharded/model-00001-of-00002.safetensors")).unwrap();
    std::fs::write(t.join("b.safetensors"), bytes).unwrap();
    std::fs::write(t.join("a.safetensors"), other).unwrap();
    std::fs::write(t.join("notes.txt"), "not a shard").unwrap();
    let st = SafeTensors::open(t.path()).unwrap();
    assert_eq!(st.tensors().keys().collect::<Vec<_>>(), ["layers.0.a", "layers.0.b", "layers.1.c"], "a.safetensors first");
    let empty = TempDir::new("st-empty");
    let e = SafeTensors::open(empty.path()).err().unwrap().to_string();
    assert!(e.contains("no .safetensors files in"), "{e}");
}

/// Builds a safetensors file: header JSON text and data.
fn file_bytes(header: &str, data: &[u8]) -> Vec<u8> {
    let mut b = (header.len() as u64).to_le_bytes().to_vec();
    b.extend_from_slice(header.as_bytes());
    b.extend_from_slice(data);
    b
}

fn open_bytes(bytes: &[u8]) -> Result<St, Error> {
    let t = TempDir::new("st-bad");
    let p = t.join("x.safetensors");
    std::fs::write(&p, bytes).unwrap();
    SafeTensors::open(&p)
}

fn fail(bytes: &[u8], contains: &str, what: &str) {
    match open_bytes(bytes) {
        Ok(_) => panic!("{what}: opened"),
        Err(e) => assert!(e.to_string().contains(contains), "{what}: '{e}' should contain '{contains}'"),
    }
}

#[test]
fn malformed_headers_are_refused() {
    let ok = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
    assert_eq!(open_bytes(&file_bytes(ok, &[0; 8])).unwrap().tensors().len(), 1);
    fail(&[1, 2, 3], "too small for safetensors", "three bytes");
    fail(&file_bytes(ok, &[0; 8])[..20], "invalid safetensors header length", "truncated header");
    fail(&[0; 8], "invalid safetensors header length 0", "zero header length");
    let mut huge = vec![0xFF; 8];
    huge.extend_from_slice(b"{}");
    fail(&huge, "invalid safetensors header length -1", "length above i64::MAX");
    fail(&file_bytes("{not json", &[]), "invalid safetensors header", "bad JSON");
    fail(&file_bytes("[1,2]", &[]), "invalid safetensors header", "header that is not an object");
    fail(&file_bytes(r#"{"a":5}"#, &[]), "malformed entry for a", "entry that is not an object");
    fail(&file_bytes(r#"{"a":{"shape":[1],"data_offsets":[0,4]}}"#, &[0; 4]), "missing dtype for tensor a", "no dtype");
    fail(&file_bytes(r#"{"a":{"dtype":"F4","shape":[1],"data_offsets":[0,4]}}"#, &[0; 4]), "unsupported dtype 'F4' for tensor a", "dtype");
    fail(&file_bytes(r#"{"a":{"dtype":"F32","data_offsets":[0,4]}}"#, &[0; 4]), "malformed entry for a", "no shape");
    fail(&file_bytes(r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0]}}"#, &[0; 4]), "malformed entry for a", "one offset");
    fail(&file_bytes(r#"{"a":{"dtype":"F32","shape":["x"],"data_offsets":[0,4]}}"#, &[0; 4]), "malformed entry for a", "string dim");
    fail(&file_bytes(r#"{"a":{"dtype":"F32","shape":[-1],"data_offsets":[0,4]}}"#, &[0; 4]), "negative dimension in shape of a", "negative dim");
    fail(
        &file_bytes(r#"{"a":{"dtype":"F32","shape":[4611686018427387904,4],"data_offsets":[0,4]}}"#, &[0; 4]),
        "shape of a overflows",
        "overflowing shape",
    );
    fail(&file_bytes(r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#, &[0; 8]), "bad data_offsets for a (0..4, expected 8 bytes", "size mismatch");
    fail(&file_bytes(r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#, &[0; 4]), "bad data_offsets for a", "past the end");
    fail(&file_bytes(r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}}"#, &[0; 8]), "bad data_offsets for a", "end before begin");
    fail(&file_bytes(r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[-4,0]}}"#, &[0; 8]), "bad data_offsets for a", "negative begin");
    fail(
        &file_bytes(
            r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#,
            &[0; 12],
        ),
        "data_offsets of a (0..8) and b (4..12) overlap",
        "overlapping ranges",
    );
    // empty tensors never overlap anything
    let two = r#"{"e":{"dtype":"F32","shape":[0],"data_offsets":[4,4]},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
    assert_eq!(open_bytes(&file_bytes(two, &[0; 8])).unwrap().tensors().len(), 2);
}

#[test]
fn a_name_defined_in_two_shards_is_refused() {
    let t = TempDir::new("st-dup");
    let h = r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    std::fs::write(t.join("1.safetensors"), file_bytes(h, &[0; 4])).unwrap();
    std::fs::write(t.join("2.safetensors"), file_bytes(h, &[0; 4])).unwrap();
    let e = SafeTensors::open(t.path()).err().unwrap().to_string();
    assert!(e.contains("duplicate tensor a (also in") && e.contains("1.safetensors"), "{e}");
}

/// QuantFormatsTest.fp8Codes: every FP8 byte against a decoder written from the format's definition.
fn ref_e4m3(b: u32) -> f64 {
    let (s, e, m) = ((b >> 7) & 1, (b >> 3) & 15, b & 7);
    let v = if e == 15 && m == 7 {
        return f64::NAN;
    } else if e == 0 {
        m as f64 / 8.0 * 2f64.powi(-6)
    } else {
        (1.0 + m as f64 / 8.0) * 2f64.powi(e as i32 - 7)
    };
    if s == 1 { -v } else { v }
}

fn ref_e5m2(b: u32) -> f64 {
    let (s, e, m) = ((b >> 7) & 1, (b >> 2) & 31, b & 3);
    let v = if e == 31 {
        if m == 0 { f64::INFINITY } else { f64::NAN }
    } else if e == 0 {
        m as f64 / 4.0 * 2f64.powi(-14)
    } else {
        (1.0 + m as f64 / 4.0) * 2f64.powi(e as i32 - 15)
    };
    if s == 1 { -v } else { v }
}

#[test]
fn all_fp8_codes_decode_exactly() {
    for b in 0..256u32 {
        for (got, want, name) in [
            (safetensors::e4m3_to_float(b as u8), ref_e4m3(b), "E4M3"),
            (safetensors::e5m2_to_float(b as u8), ref_e5m2(b), "E5M2"),
        ] {
            if want.is_nan() {
                assert!(got.is_nan(), "{name} {b:#04x}");
            } else {
                assert_eq!(got as f64, want, "{name} {b:#04x}");
                assert_eq!(got.is_sign_negative(), b & 0x80 != 0, "{name} {b:#04x}: sign (incl. -0)");
            }
        }
    }
    // and through a tensor
    let codes: Vec<u8> = (0..=255).collect();
    let t = Tensor::new("x", DType::F8_E4M3, vec![256], Bytes::from_vec(codes.clone()));
    let v = t.to_float_vec().unwrap();
    assert_eq!(v[0x38], 1.0);
    assert!(v[0x7F].is_nan());
    let t = Tensor::new("y", DType::F8_E5M2, vec![256], Bytes::from_vec(codes));
    assert_eq!(t.to_float_vec().unwrap()[0x7C], f32::INFINITY);
}

/// The two element types that are plain bit manipulations, over every pattern.
#[test]
fn f16_and_bf16_tensors_over_all_patterns() {
    let all: Vec<u8> = (0..=u16::MAX).flat_map(|h| h.to_le_bytes()).collect();
    let t = Tensor::new("h", DType::F16, vec![65536], Bytes::from_vec(all.clone()));
    let v = t.to_float_vec().unwrap();
    for h in [0u16, 1, 0x3c00, 0x7bff, 0x8000, 0xfbff, 0x03ff, 0x0400] {
        assert_eq!(v[h as usize].to_bits(), jllm_formats::halves::f16_to_f32(h).to_bits());
    }
    assert_eq!(v[0x3c00], 1.0);
    let t = Tensor::new("b", DType::BF16, vec![65536], Bytes::from_vec(all));
    let v = t.to_float_vec().unwrap();
    assert_eq!(v[0x3f80], 1.0);
    assert_eq!(v[0xc000], -2.0);
}

struct Doubler;

impl TensorReader for Doubler {
    fn to_float(&self, start: usize, dst: &mut [f32]) -> jllm_base::Result<()> {
        for (i, o) in dst.iter_mut().enumerate() {
            *o = 2.0 * (start + i) as f32;
        }
        Ok(())
    }
}

#[test]
fn computed_tensors_use_their_reader() {
    // the packed source is not decoded by the dtype: the reader produces the floats (an MLX matrix, in M4)
    let t = Tensor::computed("m", DType::U32, vec![2, 2], Bytes::from_vec(vec![0; 16]), Arc::new(Doubler));
    assert_eq!(t.to_float_vec().unwrap(), [0.0, 2.0, 4.0, 6.0]);
    let mut tail = [0f32; 2];
    t.to_float(2, &mut tail).unwrap();
    assert_eq!(tail, [4.0, 6.0]);
    assert_eq!(format!("{t}"), "m U32[2, 2]");
}

#[test]
fn dtype_table() {
    for t in DType::ALL {
        assert_eq!(DType::parse(t.name()), Some(t));
    }
    assert_eq!(DType::parse("f32"), None, "names are case-sensitive");
    assert_eq!(
        DType::ALL.map(|t| t.bytes()),
        [8, 4, 2, 2, 8, 4, 2, 1, 8, 4, 2, 1, 1, 1, 1],
        "F64 F32 F16 BF16 I64 I32 I16 I8 U64 U32 U16 U8 BOOL F8_E4M3 F8_E5M2"
    );
}
