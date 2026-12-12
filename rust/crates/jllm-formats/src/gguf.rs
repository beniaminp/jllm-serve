//! Port of gguf/GgufFile.java: a memory-mapped GGUF file (versions 2 and 3): the key/value metadata, the tensor
//! directory and zero-copy access to each tensor's bytes. See docs/16-gguf.md for the byte layout.
//!
//! A model split over `name-00001-of-0000N.gguf` files is opened as one: any part may be named, all `N` must exist,
//! the metadata is that of part 1 (llama.cpp writes it only there) and the tensors of all parts form one directory.
//! Every file is validated like [`crate::safetensors::SafeTensors`]: the header is parsed with bounds-checked reads,
//! sizes are computed with overflow checks, and each tensor must lie inside its file, be aligned to
//! `general.alignment` and not overlap another, so a truncated or corrupt file fails with an error naming the file and
//! the field instead of reading outside the mapping.
//!
//! Rust shape: the mapping is a [`Bytes`] (an `Arc` of the mapped file), tensors are `(part, offset, size)` records and
//! [`GgufFile::data`] hands out a `Bytes` slice of it. No borrows of the file are held by tensors, so a
//! [`crate::QTensor`] can outlive or be moved away from the `GgufFile` value (the mapping stays until the last slice
//! is dropped).
//!
//! Metadata values are [`MetaValue`]: every integer type is an `Int(i64)` (a `u64` above 2^63 wraps, as in Java), `f32`
//! and `f64` are `Float(f64)`, and an array has one variant per element class (`Strings`, `Ints`, `Floats`, `Bools`, and
//! `Nested` for arrays of arrays).
#![forbid(unsafe_code)]

use crate::bytes::Bytes;
use crate::ggml_type::GgmlType;
use crate::mmap::MappedFile;
use indexmap::IndexMap;
use jllm_base::{Error, Result};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The bytes `G G U F` read as a little-endian int.
pub const MAGIC: u32 = 0x4655_4747;
pub const DEFAULT_ALIGNMENT: u64 = 32;
/// ggml's `GGML_MAX_DIMS`.
pub const MAX_DIMS: u64 = 4;

// metadata value types
const T_U8: i32 = 0;
const T_I8: i32 = 1;
const T_U16: i32 = 2;
const T_I16: i32 = 3;
const T_U32: i32 = 4;
const T_I32: i32 = 5;
const T_F32: i32 = 6;
const T_BOOL: i32 = 7;
const T_STRING: i32 = 8;
const T_ARRAY: i32 = 9;
const T_U64: i32 = 10;
const T_I64: i32 = 11;
const T_F64: i32 = 12;

/// A metadata value.
#[derive(Clone, Debug, PartialEq)]
pub enum MetaValue {
    /// Every integer type (`u8` ... `u64`, `i8` ... `i64`).
    Int(i64),
    /// `f32` (widened exactly) and `f64`.
    Float(f64),
    Bool(bool),
    Str(String),
    Strings(Vec<String>),
    Ints(Vec<i64>),
    Floats(Vec<f64>),
    Bools(Vec<bool>),
    /// An array of arrays; each element is itself an array variant.
    Nested(Vec<MetaValue>),
}

impl MetaValue {
    /// `o instanceof Number n ? n.longValue() : def` of the Java code: integers, and floats truncated.
    pub fn as_long(&self) -> Option<i64> {
        match self {
            MetaValue::Int(v) => Some(*v),
            MetaValue::Float(v) => Some(*v as i64),
            _ => None,
        }
    }

    pub fn as_double(&self) -> Option<f64> {
        match self {
            MetaValue::Int(v) => Some(*v as f64),
            MetaValue::Float(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            MetaValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Number of elements of an array value.
    pub fn array_len(&self) -> Option<usize> {
        Some(match self {
            MetaValue::Strings(a) => a.len(),
            MetaValue::Ints(a) => a.len(),
            MetaValue::Floats(a) => a.len(),
            MetaValue::Bools(a) => a.len(),
            MetaValue::Nested(a) => a.len(),
            _ => return None,
        })
    }
}

impl fmt::Display for MetaValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MetaValue::Int(v) => write!(f, "{v}"),
            MetaValue::Float(v) => write!(f, "{v}"),
            MetaValue::Bool(v) => write!(f, "{v}"),
            MetaValue::Str(v) => f.write_str(v),
            other => write!(f, "<array of {}>", other.array_len().unwrap_or(0)),
        }
    }
}

/// A tensor directory entry.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub name: String,
    /// ggml's `ne`: innermost first, so `dims[0]` is the row length (the columns of a matrix) and `dims[1]` the number
    /// of rows.
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    /// The file (0-based part of a split model) holding the data.
    pub part: usize,
    /// Byte offset of the data from the start of that file.
    pub offset: u64,
    /// Byte size of the data.
    pub size: u64,
}

impl Tensor {
    /// Row length `ne[0]`.
    pub fn cols(&self) -> u64 {
        self.dims[0]
    }

    /// Number of rows: the product of the remaining dimensions.
    pub fn rows(&self) -> u64 {
        self.dims[1..].iter().product()
    }

    pub fn elements(&self) -> u64 {
        self.cols() * self.rows()
    }

    /// Bytes of one row.
    pub fn row_bytes(&self) -> u64 {
        self.ggml_type.row_bytes(self.cols())
    }
}

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {} {:?}", self.name, self.ggml_type, self.dims)
    }
}

struct Part {
    path: PathBuf,
    map: Bytes,
}

struct Header {
    metadata: IndexMap<String, MetaValue>,
    version: u32,
    alignment: u64,
}

pub struct GgufFile {
    parts: Vec<Part>,
    metadata: IndexMap<String, MetaValue>,
    tensors: IndexMap<String, Tensor>,
    version: u32,
    alignment: u64,
}

/// `^(.*)-(\d{5})-of-(\d{5})\.gguf$` without a regex: the stem and the total of a split part's file name.
fn parse_split_name(name: &str) -> Option<(&str, u32)> {
    let base = name.strip_suffix(".gguf")?;
    let b = base.as_bytes();
    let n = b.len();
    if n < 15 {
        return None;
    }
    let tail = &b[n - 15..];
    let digits = |s: &[u8]| s.iter().all(|c| c.is_ascii_digit());
    if tail[0] != b'-' || !digits(&tail[1..6]) || &tail[6..10] != b"-of-" || !digits(&tail[10..15]) {
        return None;
    }
    let total: u32 = std::str::from_utf8(&tail[10..15]).ok()?.parse().ok()?;
    Some((&base[..n - 15], total))
}

fn io_err(msg: String) -> Error {
    Error::Io(std::io::Error::other(msg))
}

/// The files of the model `file` belongs to: just `file`, or all parts of a split, in order.
fn split_files(file: &Path) -> Result<Vec<PathBuf>> {
    if !file.is_file() {
        return Err(io_err(format!("no such GGUF file: {}", file.display())));
    }
    let name = file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let Some((stem, total)) = parse_split_name(&name) else {
        return Ok(vec![file.to_path_buf()]);
    };
    if !(1..=99999).contains(&total) {
        return Err(io_err(format!("{}: invalid split count in the file name", file.display())));
    }
    let mut out = Vec::with_capacity(total as usize);
    for i in 1..=total {
        let sibling = format!("{stem}-{i:05}-of-{total:05}.gguf");
        let p = file.with_file_name(&sibling);
        if !p.is_file() {
            return Err(io_err(format!(
                "split GGUF is incomplete: {sibling} is missing (parts 1..{total} are needed; opened via {name})"
            )));
        }
        out.push(p);
    }
    Ok(out)
}

/// The names of all parts of the split set `file_name` (one of `stem-0000i-of-0000N.gguf`) belongs to, or just it.
pub fn split_names(file_name: &str) -> Vec<String> {
    match parse_split_name(file_name) {
        None => vec![file_name.to_string()],
        Some((stem, total)) => (1..=total.max(1)).map(|i| format!("{stem}-{i:05}-of-{total:05}.gguf")).collect(),
    }
}

/// Bounds-checked little-endian reader over a mapped file.
struct Cursor<'a> {
    file: &'a Path,
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn fail(&self, msg: String) -> Error {
        Error::format(format!("{}: {msg}", self.file.display()))
    }

    fn need(&self, n: u64, what: &str) -> Result<()> {
        if n > self.remaining() as u64 {
            return Err(self.fail(format!(
                "truncated header: {what} needs {n} bytes at offset {} but only {} remain",
                self.pos,
                self.remaining()
            )));
        }
        Ok(())
    }

    fn take<const N: usize>(&mut self, what: &str) -> Result<[u8; N]> {
        self.need(N as u64, what)?;
        let mut a = [0u8; N];
        a.copy_from_slice(&self.buf[self.pos..self.pos + N]);
        self.pos += N;
        Ok(a)
    }

    fn u8(&mut self, what: &str) -> Result<u8> {
        Ok(self.take::<1>(what)?[0])
    }

    fn i8(&mut self, what: &str) -> Result<i8> {
        Ok(self.u8(what)? as i8)
    }

    fn u16(&mut self, what: &str) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(what)?))
    }

    fn i16(&mut self, what: &str) -> Result<i16> {
        Ok(i16::from_le_bytes(self.take(what)?))
    }

    fn i32(&mut self, what: &str) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take(what)?))
    }

    fn u32(&mut self, what: &str) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(what)?))
    }

    fn i64(&mut self, what: &str) -> Result<i64> {
        Ok(i64::from_le_bytes(self.take(what)?))
    }

    fn f32(&mut self, what: &str) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(what)?))
    }

    fn f64(&mut self, what: &str) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(what)?))
    }

    /// A u64 that must be a plausible non-negative count or length (at most 2^62).
    fn count(&mut self, what: &str) -> Result<u64> {
        let v = self.i64(what)?;
        if !(0..=(1i64 << 62)).contains(&v) {
            return Err(self.fail(format!("invalid {what} {}", v as u64)));
        }
        Ok(v as u64)
    }

    fn string(&mut self, what: &str) -> Result<String> {
        let len = self.count(&format!("{what} length"))?;
        self.need(len, what)?;
        if len > (i32::MAX - 8) as u64 {
            return Err(self.fail(format!("{what} of {len} bytes is too long")));
        }
        let len = len as usize;
        let s = String::from_utf8_lossy(&self.buf[self.pos..self.pos + len]).into_owned();
        self.pos += len;
        Ok(s)
    }
}

fn read_value(c: &mut Cursor, ty: i32, key: &str, depth: u32) -> Result<MetaValue> {
    Ok(match ty {
        T_U8 => MetaValue::Int(c.u8(key)? as i64),
        T_I8 => MetaValue::Int(c.i8(key)? as i64),
        T_U16 => MetaValue::Int(c.u16(key)? as i64),
        T_I16 => MetaValue::Int(c.i16(key)? as i64),
        T_U32 => MetaValue::Int(c.u32(key)? as i64),
        T_I32 => MetaValue::Int(c.i32(key)? as i64),
        T_F32 => MetaValue::Float(c.f32(key)? as f64),
        T_BOOL => {
            let b = c.u8(key)?;
            if b > 1 {
                return Err(c.fail(format!("metadata {key} is a bool with value {b}")));
            }
            MetaValue::Bool(b == 1)
        }
        T_STRING => MetaValue::Str(c.string(&format!("value of {key}"))?),
        T_U64 | T_I64 => MetaValue::Int(c.i64(key)?),
        T_F64 => MetaValue::Float(c.f64(key)?),
        T_ARRAY => read_array(c, key, depth)?,
        _ => return Err(c.fail(format!("metadata {key} has unknown value type {ty}"))),
    })
}

fn read_array(c: &mut Cursor, key: &str, depth: u32) -> Result<MetaValue> {
    if depth > 4 {
        return Err(c.fail(format!("metadata {key} nests arrays too deeply")));
    }
    let et = c.i32(&format!("element type of {key}"))?;
    let n = c.count(&format!("length of {key}"))?;
    // the smallest element is one byte (a string takes 8 for its length, a nested array 12)
    let min_bytes: u64 = match et {
        T_U8 | T_I8 | T_BOOL => 1,
        T_U16 | T_I16 => 2,
        T_U32 | T_I32 | T_F32 => 4,
        T_U64 | T_I64 | T_F64 | T_STRING => 8,
        T_ARRAY => 12,
        _ => return Err(c.fail(format!("metadata {key} is an array of unknown type {et}"))),
    };
    if n > c.remaining() as u64 / min_bytes {
        return Err(c.fail(format!("array {key} claims {n} elements but only {} bytes remain", c.remaining())));
    }
    let len = n as usize;
    let el = format!("element of {key}");
    Ok(match et {
        T_STRING => MetaValue::Strings((0..len).map(|_| c.string(&el)).collect::<Result<_>>()?),
        T_F32 => MetaValue::Floats((0..len).map(|_| Ok(c.f32(key)? as f64)).collect::<Result<_>>()?),
        T_F64 => MetaValue::Floats((0..len).map(|_| c.f64(key)).collect::<Result<_>>()?),
        T_BOOL => MetaValue::Bools((0..len).map(|_| Ok(c.u8(key)? != 0)).collect::<Result<_>>()?),
        T_ARRAY => MetaValue::Nested((0..len).map(|_| read_array(c, key, depth + 1)).collect::<Result<_>>()?),
        _ => {
            let mut a = Vec::with_capacity(len);
            for _ in 0..len {
                match read_value(c, et, key, depth + 1)? {
                    MetaValue::Int(v) => a.push(v),
                    _ => unreachable!("integer element types give Int"),
                }
            }
            MetaValue::Ints(a)
        }
    })
}

struct Info {
    name: String,
    dims: Vec<u64>,
    ggml_type: GgmlType,
    offset: i64,
    size: u64,
}

fn parse_header(file: &Path, map: &[u8], part: usize, tensors: &mut IndexMap<String, Tensor>) -> Result<Header> {
    let mut c = Cursor { file, buf: map, pos: 0 };
    if map.len() < 24 {
        return Err(c.fail(format!("too small for GGUF ({} bytes)", map.len())));
    }
    let magic = c.u32("magic")?;
    if magic != MAGIC {
        return Err(c.fail(format!("not a GGUF file (magic 0x{magic:x})")));
    }
    let version = c.i32("version")?;
    if !(2..=3).contains(&version) {
        return Err(c.fail(format!("unsupported GGUF version {version} (versions 2 and 3 are read)")));
    }
    let tensor_count = c.count("tensor count")?;
    let kv_count = c.count("metadata count")?;
    // every entry takes more than 8 bytes, so a count beyond the file size is a corrupt header
    if tensor_count > map.len() as u64 / 8 || kv_count > map.len() as u64 / 8 {
        return Err(c.fail(format!(
            "implausible counts: {tensor_count} tensors, {kv_count} metadata entries in {} bytes",
            map.len()
        )));
    }
    let mut md: IndexMap<String, MetaValue> = IndexMap::new();
    for _ in 0..kv_count {
        let key = c.string("metadata key")?;
        let ty = c.i32(&format!("type of {key}"))?;
        let v = read_value(&mut c, ty, &key, 0)?;
        if md.insert(key.clone(), v).is_some() {
            return Err(c.fail(format!("duplicate metadata key {key}")));
        }
    }
    let mut alignment = DEFAULT_ALIGNMENT;
    if let Some(v) = md.get("general.alignment") {
        let a = v.as_long().unwrap_or(-1);
        if a <= 0 || a > (1 << 20) || a.count_ones() != 1 {
            return Err(c.fail(format!("invalid general.alignment {v} (a power of two is required)")));
        }
        alignment = a as u64;
    }
    let mut infos: Vec<Info> = Vec::with_capacity((tensor_count as usize).min(1 << 20));
    for _ in 0..tensor_count {
        let name = c.string("tensor name")?;
        let nd = c.u32(&format!("dimension count of {name}"))? as u64;
        if !(1..=MAX_DIMS).contains(&nd) {
            return Err(c.fail(format!("tensor {name} has {nd} dimensions (1..{MAX_DIMS} allowed)")));
        }
        let mut dims = Vec::with_capacity(nd as usize);
        let mut elements: i64 = 1;
        for _ in 0..nd {
            let d = c.i64(&format!("dimension of {name}"))?;
            if d <= 0 {
                return Err(c.fail(format!("tensor {name} has a non-positive dimension {d}")));
            }
            elements = elements
                .checked_mul(d)
                .ok_or_else(|| c.fail(format!("the shape of tensor {name} overflows")))?;
            dims.push(d as u64);
        }
        let type_id = c.i32(&format!("type of {name}"))?;
        let ggml_type = u32::try_from(type_id).ok().and_then(GgmlType::of).ok_or_else(|| {
            c.fail(format!("tensor {name} has unknown ggml type id {type_id}"))
        })?;
        if dims[0] % ggml_type.block_size() != 0 {
            return Err(c.fail(format!(
                "tensor {name} has rows of {} elements, not a multiple of the {ggml_type} block size {}",
                dims[0],
                ggml_type.block_size()
            )));
        }
        let size = (elements as u64 / ggml_type.block_size())
            .checked_mul(ggml_type.type_size())
            .ok_or_else(|| c.fail(format!("the size of tensor {name} overflows")))?;
        let offset = c.i64(&format!("offset of {name}"))?;
        infos.push(Info { name, dims, ggml_type, offset, size });
    }
    let mut data_start = (c.pos as u64).div_ceil(alignment) * alignment;
    if infos.is_empty() {
        data_start = data_start.min(map.len() as u64); // a vocabulary-only file ends at the header, unpadded
    }
    if data_start < c.pos as u64 || data_start > map.len() as u64 {
        return Err(c.fail(format!(
            "the tensor data would start at {data_start}, beyond the end of the file ({} bytes); the file is truncated",
            map.len()
        )));
    }
    let data_size = map.len() as u64 - data_start;
    let mut mine: Vec<Tensor> = Vec::with_capacity(infos.len());
    let mut names = std::collections::HashSet::new();
    for t in infos {
        if t.offset < 0 || !(t.offset as u64).is_multiple_of(alignment) {
            return Err(c.fail(format!(
                "tensor {} has offset {}, not a multiple of the alignment {alignment}",
                t.name, t.offset
            )));
        }
        let off = t.offset as u64;
        if off > data_size || t.size > data_size - off {
            return Err(c.fail(format!(
                "tensor {} ({} bytes at data offset {off}) extends beyond the end of the file ({data_size} bytes of data); the file is truncated",
                t.name, t.size
            )));
        }
        if tensors.contains_key(&t.name) || !names.insert(t.name.clone()) {
            return Err(c.fail(format!("duplicate tensor {}", t.name)));
        }
        mine.push(Tensor { name: t.name, dims: t.dims, ggml_type: t.ggml_type, part, offset: data_start + off, size: t.size });
    }
    let mut sorted: Vec<&Tensor> = mine.iter().collect();
    sorted.sort_by_key(|t| t.offset);
    for w in sorted.windows(2) {
        let (a, b) = (w[0], w[1]);
        if b.offset < a.offset + a.size {
            return Err(c.fail(format!("the data of {} and {} overlap", a.name, b.name)));
        }
    }
    for t in mine {
        tensors.insert(t.name.clone(), t);
    }
    Ok(Header { metadata: md, version: version as u32, alignment })
}

impl GgufFile {
    /// Opens `file`, and every other part when its name is `<stem>-0000i-of-0000N.gguf`.
    ///
    /// Errors if a file is missing, truncated or not a valid GGUF v2/v3 file.
    pub fn open(file: &Path) -> Result<GgufFile> {
        let files = split_files(file)?;
        let mut parts: Vec<Part> = Vec::with_capacity(files.len());
        let mut metadata = IndexMap::new();
        let mut tensors = IndexMap::new();
        let mut version = 0;
        let mut alignment = DEFAULT_ALIGNMENT;
        for (i, p) in files.iter().enumerate() {
            let map = Bytes::new(Arc::new(MappedFile::open(p)?));
            let h = parse_header(p, &map, i, &mut tensors)?;
            parts.push(Part { path: p.clone(), map });
            if i == 0 {
                metadata = h.metadata;
                version = h.version;
                alignment = h.alignment;
            } else if let Some(no) = h.metadata.get("split.no")
                && no.as_long().unwrap_or(-1) != i as i64
            {
                return Err(Error::format(format!(
                    "{}: split.no is {no} but the file name says part {}",
                    p.display(),
                    i + 1
                )));
            }
        }
        if files.len() > 1 {
            let count = metadata.get("split.count").and_then(MetaValue::as_long).unwrap_or(files.len() as i64);
            if count != files.len() as i64 {
                return Err(Error::format(format!(
                    "{}: split.count is {count} but {} files are named -of-{:05}",
                    files[0].display(),
                    files.len(),
                    files.len()
                )));
            }
        }
        Ok(GgufFile { parts, metadata, tensors, version, alignment })
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    /// `general.alignment` (32 when the file does not set it).
    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    pub fn metadata(&self) -> &IndexMap<String, MetaValue> {
        &self.metadata
    }

    pub fn has(&self, key: &str) -> bool {
        self.metadata.contains_key(key)
    }

    pub fn get(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key)
    }

    pub fn str<'a>(&'a self, key: &str, def: &'a str) -> &'a str {
        self.metadata.get(key).and_then(MetaValue::as_str).unwrap_or(def)
    }

    pub fn num(&self, key: &str, def: i64) -> i64 {
        self.metadata.get(key).and_then(MetaValue::as_long).unwrap_or(def)
    }

    pub fn dbl(&self, key: &str, def: f64) -> f64 {
        self.metadata.get(key).and_then(MetaValue::as_double).unwrap_or(def)
    }

    pub fn bool(&self, key: &str, def: bool) -> bool {
        self.metadata.get(key).and_then(MetaValue::as_bool).unwrap_or(def)
    }

    /// The string array under `key`.
    pub fn strings(&self, key: &str) -> Option<&[String]> {
        match self.metadata.get(key) {
            Some(MetaValue::Strings(a)) => Some(a),
            _ => None,
        }
    }

    /// The integer array under `key`.
    pub fn longs(&self, key: &str) -> Option<&[i64]> {
        match self.metadata.get(key) {
            Some(MetaValue::Ints(a)) => Some(a),
            _ => None,
        }
    }

    /// The float array under `key`.
    pub fn doubles(&self, key: &str) -> Option<&[f64]> {
        match self.metadata.get(key) {
            Some(MetaValue::Floats(a)) => Some(a),
            _ => None,
        }
    }

    /// All tensors, in file order (part by part).
    pub fn tensors(&self) -> &IndexMap<String, Tensor> {
        &self.tensors
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// The tensor `name`; `InvalidArgument` if the file has none.
    pub fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.tensors.get(name).ok_or_else(|| {
            let first = self.parts[0].path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            Error::invalid(format!("tensor not found in {first}: {name}"))
        })
    }

    /// The mapped bytes of `t`, a slice of the file mapping (no copy).
    pub fn data(&self, t: &Tensor) -> Bytes {
        self.parts[t.part].map.slice(t.offset as usize, t.size as usize)
    }

    /// The whole mapping of part `i`, for callers that bind page ranges of it.
    pub fn mapping(&self, part: usize) -> &Bytes {
        &self.parts[part].map
    }

    /// Total size of all parts in bytes.
    pub fn byte_size(&self) -> u64 {
        self.parts.iter().map(|p| p.map.len() as u64).sum()
    }

    pub fn paths(&self) -> Vec<&Path> {
        self.parts.iter().map(|p| p.path.as_path()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_name_pattern() {
        assert_eq!(parse_split_name("m-00002-of-00003.gguf"), Some(("m", 3)));
        assert_eq!(parse_split_name("a-b-00001-of-00010.gguf"), Some(("a-b", 10)));
        assert_eq!(parse_split_name("-00001-of-00002.gguf"), Some(("", 2)));
        assert_eq!(parse_split_name("plain.gguf"), None);
        assert_eq!(parse_split_name("m-0001-of-00003.gguf"), None);
        assert_eq!(parse_split_name("m-00001-of-00003.gguf.bak"), None);
        assert_eq!(parse_split_name("m-0000x-of-00003.gguf"), None);
        assert_eq!(
            split_names("m-00002-of-00003.gguf"),
            vec!["m-00001-of-00003.gguf", "m-00002-of-00003.gguf", "m-00003-of-00003.gguf"]
        );
        assert_eq!(split_names("plain.gguf"), vec!["plain.gguf"]);
    }
}
