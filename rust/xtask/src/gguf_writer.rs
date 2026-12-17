//! Port of the test helper `GgufWriter.java`: a minimal GGUF v3 writer with typed metadata, tensors with raw block
//! bytes and a chosen alignment.
//!
//! [`GgufWriter::overwrite_duplicates`] is the behaviour `HfToGguf.java` relies on (gguf-py's "Duplicated key name,
//! overwriting it"): a key written again replaces its first value in place. By default a duplicate is written as it is.
#![allow(clippy::collapsible_if)]
#![forbid(unsafe_code)]
#![allow(dead_code)]

use jllm_formats::GgmlType;
use std::io;
use std::path::Path;

pub const U8: i32 = 0;
pub const I8: i32 = 1;
pub const U16: i32 = 2;
pub const I16: i32 = 3;
pub const U32: i32 = 4;
pub const I32: i32 = 5;
pub const F32: i32 = 6;
pub const BOOL: i32 = 7;
pub const STRING: i32 = 8;
pub const ARRAY: i32 = 9;
pub const U64: i32 = 10;
pub const I64: i32 = 11;
pub const F64: i32 = 12;

#[derive(Clone)]
pub struct GgufWriter {
    kv: Vec<(String, Vec<u8>)>,
    tensors: Vec<(String, u32, Vec<i64>, Vec<u8>)>,
    alignment: u64,
    version: i32,
    overwrite: bool,
}

fn put_string(o: &mut Vec<u8>, s: &str) {
    o.extend_from_slice(&(s.len() as i64).to_le_bytes());
    o.extend_from_slice(s.as_bytes());
}

impl Default for GgufWriter {
    fn default() -> Self {
        GgufWriter { kv: vec![], tensors: vec![], alignment: 32, version: 3, overwrite: false }
    }
}

impl GgufWriter {
    pub fn new() -> GgufWriter {
        GgufWriter::default()
    }

    pub fn version(mut self, v: i32) -> Self {
        self.version = v;
        self
    }

    pub fn alignment(mut self, a: u64) -> Self {
        self.alignment = a;
        self
    }

    /// A key written again replaces its value in place (as gguf-py does).
    pub fn overwrite_duplicates(mut self) -> Self {
        self.overwrite = true;
        self
    }

    pub fn has(&self, key: &str) -> bool {
        self.kv.iter().any(|(k, _)| k == key)
    }

    fn put(&mut self, key: &str, ty: i32, value: Vec<u8>) {
        let mut o = ty.to_le_bytes().to_vec();
        o.extend(value);
        if self.overwrite {
            if let Some((_, v)) = self.kv.iter_mut().find(|(k, _)| k == key) {
                *v = o;
                return;
            }
        }
        self.kv.push((key.to_string(), o));
    }

    pub fn u32(&mut self, key: &str, v: u32) -> &mut Self {
        self.put(key, U32, v.to_le_bytes().to_vec());
        self
    }

    pub fn i32(&mut self, key: &str, v: i32) -> &mut Self {
        self.put(key, I32, v.to_le_bytes().to_vec());
        self
    }

    pub fn u64(&mut self, key: &str, v: u64) -> &mut Self {
        self.put(key, U64, v.to_le_bytes().to_vec());
        self
    }

    pub fn f32(&mut self, key: &str, v: f32) -> &mut Self {
        self.put(key, F32, v.to_le_bytes().to_vec());
        self
    }

    pub fn f64(&mut self, key: &str, v: f64) -> &mut Self {
        self.put(key, F64, v.to_le_bytes().to_vec());
        self
    }

    pub fn bool(&mut self, key: &str, v: bool) -> &mut Self {
        self.put(key, BOOL, vec![v as u8]);
        self
    }

    pub fn u8(&mut self, key: &str, v: u8) -> &mut Self {
        self.put(key, U8, vec![v]);
        self
    }

    pub fn i16(&mut self, key: &str, v: i16) -> &mut Self {
        self.put(key, I16, v.to_le_bytes().to_vec());
        self
    }

    pub fn str(&mut self, key: &str, v: &str) -> &mut Self {
        let mut o = vec![];
        put_string(&mut o, v);
        self.put(key, STRING, o);
        self
    }

    pub fn strings<S: AsRef<str>>(&mut self, key: &str, v: &[S]) -> &mut Self {
        let mut o = STRING.to_le_bytes().to_vec();
        o.extend_from_slice(&(v.len() as i64).to_le_bytes());
        for s in v {
            put_string(&mut o, s.as_ref());
        }
        self.put(key, ARRAY, o);
        self
    }

    pub fn i32s(&mut self, key: &str, v: &[i32]) -> &mut Self {
        self.put(key, ARRAY, i32_array(v));
        self
    }

    pub fn bools(&mut self, key: &str, v: &[bool]) -> &mut Self {
        let mut o = BOOL.to_le_bytes().to_vec();
        o.extend_from_slice(&(v.len() as i64).to_le_bytes());
        o.extend(v.iter().map(|&b| b as u8));
        self.put(key, ARRAY, o);
        self
    }

    pub fn f32s(&mut self, key: &str, v: &[f32]) -> &mut Self {
        let mut o = F32.to_le_bytes().to_vec();
        o.extend_from_slice(&(v.len() as i64).to_le_bytes());
        for x in v {
            o.extend_from_slice(&x.to_le_bytes());
        }
        self.put(key, ARRAY, o);
        self
    }

    /// An array of arrays of i32 (nested arrays are legal GGUF).
    pub fn nested(&mut self, key: &str, v: &[&[i32]]) -> &mut Self {
        let mut o = ARRAY.to_le_bytes().to_vec();
        o.extend_from_slice(&(v.len() as i64).to_le_bytes());
        for a in v {
            o.extend(i32_array(a));
        }
        self.put(key, ARRAY, o);
        self
    }

    /// `dims` in ggml order (innermost first).
    pub fn tensor(&mut self, name: &str, ty: GgmlType, dims: &[i64], data: Vec<u8>) -> &mut Self {
        self.tensors.push((name.to_string(), ty.id(), dims.to_vec(), data));
        self
    }

    /// An F32 tensor, dims innermost first.
    pub fn f32_tensor(&mut self, name: &str, dims: &[i64], v: &[f32]) -> &mut Self {
        let data = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.tensor(name, GgmlType::F32, dims, data)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut o = vec![];
        o.extend_from_slice(&0x4655_4747u32.to_le_bytes());
        o.extend_from_slice(&self.version.to_le_bytes());
        o.extend_from_slice(&(self.tensors.len() as i64).to_le_bytes());
        o.extend_from_slice(&(self.kv.len() as i64).to_le_bytes());
        for (k, v) in &self.kv {
            put_string(&mut o, k);
            o.extend_from_slice(v);
        }
        let a = self.alignment;
        let mut off = 0u64;
        let mut offsets = vec![];
        for (name, ty, dims, data) in &self.tensors {
            put_string(&mut o, name);
            o.extend_from_slice(&(dims.len() as i32).to_le_bytes());
            for d in dims {
                o.extend_from_slice(&d.to_le_bytes());
            }
            o.extend_from_slice(&(*ty as i32).to_le_bytes());
            off = off.div_ceil(a) * a;
            o.extend_from_slice(&(off as i64).to_le_bytes());
            offsets.push(off);
            off += data.len() as u64;
        }
        while !(o.len() as u64).is_multiple_of(a) {
            o.push(0);
        }
        let start = o.len() as u64;
        for (i, t) in self.tensors.iter().enumerate() {
            while (o.len() as u64) < start + offsets[i] {
                o.push(0);
            }
            o.extend_from_slice(&t.3);
        }
        o
    }

    pub fn write(&self, p: &Path) -> io::Result<()> {
        std::fs::write(p, self.to_bytes())
    }
}

fn i32_array(v: &[i32]) -> Vec<u8> {
    let mut o = I32.to_le_bytes().to_vec();
    o.extend_from_slice(&(v.len() as i64).to_le_bytes());
    for x in v {
        o.extend_from_slice(&x.to_le_bytes());
    }
    o
}
