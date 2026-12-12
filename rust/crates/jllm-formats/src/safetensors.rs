//! Port of safetensors/SafeTensors.java: reader for the [safetensors](https://github.com/huggingface/safetensors)
//! format.
//!
//! File layout: `u64` little-endian header size N, N bytes of JSON header, then raw tensor data. Files are
//! memory-mapped, so opening is instant and tensors are read lazily from the page cache. Sharded checkpoints
//! (`model.safetensors.index.json`) are supported. Every header is validated: a name defined twice, a missing dtype,
//! `data_offsets` that do not match the shape, and tensors whose byte ranges overlap are all rejected, because loading
//! such a file would silently read the wrong data.
//!
//! The header JSON is parsed with [`jllm_base::json`] (key order preserved, like Java's `LinkedHashMap`).
#![forbid(unsafe_code)]

use crate::bytes::Bytes;
use crate::halves::{bf16_to_f32, f16_to_f32};
use crate::mmap::MappedFile;
use indexmap::IndexMap;
use jllm_base::json::{self, Value};
use jllm_base::{Error, Result};
use std::collections::BTreeSet;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};

/// The element types of the format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum DType {
    F64,
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    BOOL,
    /// OCP FP8 `float8_e4m3fn`: 1 sign, 4 exponent (bias 7), 3 mantissa bits, no infinities, NaN = S.1111.111.
    F8_E4M3,
    /// OCP FP8 `float8_e5m2`: the upper byte of an IEEE half (bias 15, 2 mantissa bits, with inf and NaN).
    F8_E5M2,
}

impl DType {
    pub const ALL: [DType; 15] = [
        DType::F64,
        DType::F32,
        DType::F16,
        DType::BF16,
        DType::I64,
        DType::I32,
        DType::I16,
        DType::I8,
        DType::U64,
        DType::U32,
        DType::U16,
        DType::U8,
        DType::BOOL,
        DType::F8_E4M3,
        DType::F8_E5M2,
    ];

    /// Bytes per element.
    pub const fn bytes(self) -> usize {
        match self {
            DType::F64 | DType::I64 | DType::U64 => 8,
            DType::F32 | DType::I32 | DType::U32 => 4,
            DType::F16 | DType::BF16 | DType::I16 | DType::U16 => 2,
            DType::I8 | DType::U8 | DType::BOOL | DType::F8_E4M3 | DType::F8_E5M2 => 1,
        }
    }

    /// The name used in the header JSON (and the Java enum constant).
    pub const fn name(self) -> &'static str {
        match self {
            DType::F64 => "F64",
            DType::F32 => "F32",
            DType::F16 => "F16",
            DType::BF16 => "BF16",
            DType::I64 => "I64",
            DType::I32 => "I32",
            DType::I16 => "I16",
            DType::I8 => "I8",
            DType::U64 => "U64",
            DType::U32 => "U32",
            DType::U16 => "U16",
            DType::U8 => "U8",
            DType::BOOL => "BOOL",
            DType::F8_E4M3 => "F8_E4M3",
            DType::F8_E5M2 => "F8_E5M2",
        }
    }

    pub fn parse(s: &str) -> Option<DType> {
        DType::ALL.into_iter().find(|t| t.name() == s)
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// `value * 2^e` exactly, for `e` in the normal range.
fn scalb(m: f32, e: i32) -> f32 {
    m * f32::from_bits(((e + 127) as u32) << 23)
}

/// The 256 values of `F8_E4M3` and of `F8_E5M2`, indexed by the byte.
static E4M3: LazyLock<[f32; 256]> = LazyLock::new(|| {
    let mut t = [0f32; 256];
    for (b, out) in t.iter_mut().enumerate() {
        let exp = (b >> 3) & 0xF;
        let man = (b & 7) as i32;
        let v = if exp == 0xF && man == 7 {
            f32::NAN
        } else if exp == 0 {
            scalb(man as f32, -9) // subnormal: man/8 * 2^(1-7)
        } else {
            scalb((8 + man) as f32, exp as i32 - 10) // (1 + man/8) * 2^(exp-7)
        };
        *out = if b & 0x80 != 0 { -v } else { v };
    }
    t
});

static E5M2: LazyLock<[f32; 256]> = LazyLock::new(|| {
    let mut t = [0f32; 256];
    for (b, out) in t.iter_mut().enumerate() {
        *out = f16_to_f32((b as u16) << 8);
    }
    t
});

/// The exact value of an FP8 E4M3 (`float8_e4m3fn`) byte.
pub fn e4m3_to_float(b: u8) -> f32 {
    E4M3[b as usize]
}

/// The exact value of an FP8 E5M2 byte (the upper half of a float16).
pub fn e5m2_to_float(b: u8) -> f32 {
    E5M2[b as usize]
}

/// Produces the floats of a computed tensor (e.g. a dequantized MLX matrix) instead of reading them from the bytes.
pub trait TensorReader: Send + Sync {
    /// Fills `dst` with `dst.len()` floats from flat element index `start`.
    fn to_float(&self, start: usize, dst: &mut [f32]) -> Result<()>;
}

/// A tensor view over mapped file memory, or a computed tensor (`reader` is set: its floats are produced by the reader
/// and `data` is the packed source, `dtype` its type).
#[derive(Clone)]
pub struct Tensor {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<i64>,
    pub data: Bytes,
    reader: Option<Arc<dyn TensorReader>>,
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self}")
    }
}

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}{:?}", self.name, self.dtype, self.shape)
    }
}

impl Tensor {
    pub fn new(name: impl Into<String>, dtype: DType, shape: Vec<i64>, data: Bytes) -> Tensor {
        Tensor { name: name.into(), dtype, shape, data, reader: None }
    }

    /// A tensor whose floats come from `reader`.
    pub fn computed(
        name: impl Into<String>,
        dtype: DType,
        shape: Vec<i64>,
        data: Bytes,
        reader: Arc<dyn TensorReader>,
    ) -> Tensor {
        Tensor { name: name.into(), dtype, shape, data, reader: Some(reader) }
    }

    /// Number of elements (1 for a scalar, an empty shape).
    pub fn numel(&self) -> usize {
        self.shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(usize::try_from(d).ok()?))
            .expect("tensor shape overflows")
    }

    /// Dimension `i` as an `usize`.
    pub fn dim(&self, i: usize) -> usize {
        usize::try_from(self.shape[i]).expect("dimension fits in usize")
    }

    /// Converts `dst.len()` elements starting at flat element index `start` to f32. Handles F32, F16, BF16, F64 and
    /// the two FP8 types; any other dtype is `Unsupported`.
    pub fn to_float(&self, start: usize, dst: &mut [f32]) -> Result<()> {
        if let Some(r) = &self.reader {
            return r.to_float(start, dst);
        }
        let n = dst.len();
        let numel = self.numel();
        if start.checked_add(n).is_none_or(|end| end > numel) {
            return Err(Error::invalid(format!(
                "elements {start}..{} are outside tensor {} of {numel} elements",
                start.saturating_add(n),
                self.name
            )));
        }
        let d = &self.data[..];
        match self.dtype {
            DType::F32 => {
                for (o, c) in dst.iter_mut().zip(d[start * 4..(start + n) * 4].chunks_exact(4)) {
                    *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
            DType::BF16 => {
                for (o, c) in dst.iter_mut().zip(d[start * 2..(start + n) * 2].chunks_exact(2)) {
                    *o = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                }
            }
            DType::F16 => {
                for (o, c) in dst.iter_mut().zip(d[start * 2..(start + n) * 2].chunks_exact(2)) {
                    *o = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                }
            }
            DType::F8_E4M3 | DType::F8_E5M2 => {
                let table: &[f32; 256] = if self.dtype == DType::F8_E4M3 { &E4M3 } else { &E5M2 };
                for (o, &b) in dst.iter_mut().zip(&d[start..start + n]) {
                    *o = table[b as usize];
                }
            }
            DType::F64 => {
                for (o, c) in dst.iter_mut().zip(d[start * 8..(start + n) * 8].chunks_exact(8)) {
                    *o = f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32;
                }
            }
            other => {
                return Err(Error::Unsupported(format!("cannot convert {other} tensor {} to float", self.name)));
            }
        }
        Ok(())
    }

    /// All elements as f32.
    pub fn to_float_vec(&self) -> Result<Vec<f32>> {
        let mut out = vec![0f32; self.numel()];
        self.to_float(0, &mut out)?;
        Ok(out)
    }
}

/// An opened checkpoint: a file, or all shards of a model directory.
pub struct SafeTensors {
    tensors: IndexMap<String, Tensor>,
    metadata: IndexMap<String, String>,
}

/// True for a plain `.safetensors` file name: no directory components, no `..`, not blank.
pub fn is_shard_name(s: &str) -> bool {
    !s.trim().is_empty()
        && !s.contains('/')
        && !s.contains('\\')
        && !s.contains("..")
        && !s.contains('\0')
        && s.ends_with(".safetensors")
}

/// Reads the `weight_map` of a `model.safetensors.index.json`: tensor name to shard file name. The index is
/// downloaded data, so every shard name must satisfy [`is_shard_name`].
pub fn read_weight_map(index: &Path) -> Result<IndexMap<String, String>> {
    let text = std::fs::read_to_string(index)?;
    let root = json::parse(&text).map_err(|e| Error::Io(std::io::Error::other(format!("{}: {e}", index.display()))))?;
    let Some(weight_map) = root.map("weight_map") else {
        return Err(Error::format(format!("{} has no weight_map", index.display())));
    };
    let mut m = IndexMap::new();
    for (k, v) in weight_map {
        match v {
            Value::Str(s) if is_shard_name(s) => {
                m.insert(k.clone(), s.clone());
            }
            other => {
                let shown = match other {
                    Value::Str(s) => s.clone(),
                    o => json::write(o),
                };
                return Err(Error::format(format!("{}: invalid shard file name {shown} for {k}", index.display())));
            }
        }
    }
    Ok(m)
}

/// A tensor's byte range in the data section, for the overlap check.
struct Range {
    name: String,
    begin: u64,
    end: u64,
}

fn number(v: &Value) -> Option<i64> {
    match v {
        Value::Long(n) => Some(*n),
        Value::Double(d) => Some(*d as i64),
        Value::Float(f) => Some(*f as i64),
        _ => None,
    }
}

/// `String.valueOf` of a JSON value in the `__metadata__` object (the format says strings only).
fn display_value(v: &Value) -> String {
    match v {
        Value::Str(s) => s.clone(),
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Long(n) => n.to_string(),
        Value::Double(d) => jllm_base::javafmt::double_to_string(*d),
        other => json::write(other),
    }
}

/// Parses one file's header into `tensors`. A name already defined (by this file or an earlier shard) and tensors
/// whose `data_offsets` overlap are rejected.
fn read_file(
    file: &Path,
    tensors: &mut IndexMap<String, Tensor>,
    defined_in: &mut std::collections::HashMap<String, PathBuf>,
    metadata: &mut IndexMap<String, String>,
) -> Result<()> {
    let fail = |msg: String| Error::format(format!("{}: {msg}", file.display()));
    let mapped = Bytes::new(Arc::new(MappedFile::open(file)?));
    if mapped.len() < 8 {
        return Err(fail("too small for safetensors".into()));
    }
    let header_len = u64::from_le_bytes(mapped[..8].try_into().expect("8 bytes"));
    // Java reads a signed long: a length above 2^63 is negative there, and invalid here
    if header_len == 0 || header_len > i64::MAX as u64 || 8 + header_len > mapped.len() as u64 || header_len > 100_000_000
    {
        return Err(fail(format!("invalid safetensors header length {}", header_len as i64)));
    }
    let header_bytes = &mapped[8..8 + header_len as usize];
    let header_text = String::from_utf8_lossy(header_bytes);
    let header = json::parse_object(&header_text).map_err(|e| fail(format!("invalid safetensors header: {e}")))?;
    let data_start = 8 + header_len;
    let data_size = mapped.len() as u64 - data_start;
    let mut ranges: Vec<Range> = Vec::with_capacity(header.len());
    for (name, info) in &header {
        if name == "__metadata__" {
            if let Value::Object(m) = info {
                for (k, v) in m {
                    metadata.insert(k.clone(), display_value(v));
                }
            }
            continue;
        }
        if let Some(other) = defined_in.get(name) {
            let also = if other == file { String::new() } else { format!(" (also in {})", other.display()) };
            return Err(fail(format!("duplicate tensor {name}{also}")));
        }
        if !matches!(info, Value::Object(_)) {
            return Err(fail(format!("malformed entry for {name}")));
        }
        let dtype_name = info.get("dtype").and_then(Value::as_str);
        let dtype = dtype_name.and_then(DType::parse);
        let Some(dtype) = dtype else {
            return Err(fail(match dtype_name {
                None => format!("missing dtype for tensor {name}"),
                Some(d) => format!("unsupported dtype '{d}' for tensor {name}"),
            }));
        };
        let (shape_list, offsets) = (info.list("shape"), info.list("data_offsets"));
        let (Some(shape_list), Some(offsets)) = (shape_list, offsets) else {
            return Err(fail(format!("malformed entry for {name}")));
        };
        if offsets.len() != 2
            || !shape_list.iter().all(|o| number(o).is_some())
            || !offsets.iter().all(|o| number(o).is_some())
        {
            return Err(fail(format!("malformed entry for {name}")));
        }
        let shape: Vec<i64> = shape_list.iter().map(|o| number(o).expect("checked")).collect();
        let begin = number(&offsets[0]).expect("checked");
        let end = number(&offsets[1]).expect("checked");
        let mut numel: u64 = 1;
        for &d in &shape {
            if d < 0 {
                return Err(fail(format!("negative dimension in shape of {name}")));
            }
            numel = numel.checked_mul(d as u64).ok_or_else(|| fail(format!("shape of {name} overflows")))?;
        }
        let bytes = numel.checked_mul(dtype.bytes() as u64).ok_or_else(|| fail(format!("shape of {name} overflows")))?;
        if begin < 0 || end < begin || end as u64 > data_size || (end - begin) as u64 != bytes {
            return Err(fail(format!(
                "bad data_offsets for {name} ({begin}..{end}, expected {bytes} bytes, {data_size} available)"
            )));
        }
        let (begin, end) = (begin as u64, end as u64);
        let slice = mapped
            .try_slice((data_start + begin) as usize, (end - begin) as usize)
            .ok_or_else(|| fail(format!("cannot map tensor {name}")))?;
        tensors.insert(name.clone(), Tensor::new(name.clone(), dtype, shape, slice));
        defined_in.insert(name.clone(), file.to_path_buf());
        if end > begin {
            ranges.push(Range { name: name.clone(), begin, end });
        }
    }
    ranges.sort_by_key(|r| r.begin);
    for w in ranges.windows(2) {
        let (prev, cur) = (&w[0], &w[1]);
        if cur.begin < prev.end {
            return Err(fail(format!(
                "data_offsets of {} ({}..{}) and {} ({}..{}) overlap",
                prev.name, prev.begin, prev.end, cur.name, cur.begin, cur.end
            )));
        }
    }
    Ok(())
}

impl SafeTensors {
    /// Opens a single `.safetensors` file or a model directory (single file, sharded index or all files).
    pub fn open(path: &Path) -> Result<SafeTensors> {
        let files: Vec<PathBuf> = if path.is_dir() {
            let index = path.join("model.safetensors.index.json");
            let files: Vec<PathBuf> = if index.is_file() {
                let shards: BTreeSet<String> = read_weight_map(&index)?.into_values().collect();
                shards.into_iter().map(|s| path.join(s)).collect()
            } else {
                let mut v: Vec<PathBuf> = std::fs::read_dir(path)?
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().ends_with(".safetensors")))
                    .collect();
                v.sort();
                v
            };
            if files.is_empty() {
                return Err(Error::Io(std::io::Error::other(format!("no .safetensors files in {}", path.display()))));
            }
            files
        } else {
            vec![path.to_path_buf()]
        };
        let mut tensors = IndexMap::new();
        let mut defined_in = std::collections::HashMap::new();
        let mut metadata = IndexMap::new();
        for f in &files {
            read_file(f, &mut tensors, &mut defined_in, &mut metadata)?;
        }
        Ok(SafeTensors { tensors, metadata })
    }

    pub fn tensors(&self) -> &IndexMap<String, Tensor> {
        &self.tensors
    }

    pub fn metadata(&self) -> &IndexMap<String, String> {
        &self.metadata
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// The tensor `name`; `InvalidArgument` if there is none.
    pub fn get(&self, name: &str) -> Result<&Tensor> {
        self.tensors.get(name).ok_or_else(|| Error::invalid(format!("tensor not found: {name}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_names() {
        assert!(is_shard_name("model-00001-of-00002.safetensors"));
        assert!(!is_shard_name("../evil.safetensors"));
        assert!(!is_shard_name("dir/x.safetensors"));
        assert!(!is_shard_name("dir\\x.safetensors"));
        assert!(!is_shard_name("  "));
        assert!(!is_shard_name("x.bin"));
        assert!(!is_shard_name("a\0b.safetensors"));
    }

    #[test]
    fn fp8_corners() {
        assert_eq!(e4m3_to_float(0x7E), 448.0);
        assert_eq!(e4m3_to_float(0x01), 0.001953125);
        assert_eq!(e4m3_to_float(0x08), 0.015625);
        assert_eq!(e4m3_to_float(0x38), 1.0);
        assert_eq!(e4m3_to_float(0xC4), -3.0);
        assert!(e4m3_to_float(0x7F).is_nan() && e4m3_to_float(0xFF).is_nan());
        assert_eq!(e4m3_to_float(0x78), 256.0);
        assert_eq!(e5m2_to_float(0x7B), 57344.0);
        assert_eq!(e5m2_to_float(0x7C), f32::INFINITY);
        assert_eq!(e5m2_to_float(0x01), 2f32.powi(-16));
        assert_eq!(e5m2_to_float(0x3C), 1.0);
    }
}
