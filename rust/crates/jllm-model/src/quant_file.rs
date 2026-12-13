//! Port of `model/QuantFile.java`: jllm's own on-disk format for quantized weights, so a model is quantized once and
//! memory-mapped afterwards. Byte-compatible with the Java build: a cache written by one opens in the other, and the same
//! tensors written by either give identical files (docs/30 §30.7.3).
//!
//! Two files. `jllm-<quant>.bin` (for a non-default embedding / LM head format `jllm-<quant>-h6k.bin`, see [`stem`]) holds
//! page-aligned blobs in exactly the [`QTensor`] memory layout, so a mapped slice is used directly (even zero-copy by
//! Metal). `jllm-<quant>.json` describes them:
//! `{"version", "layout", "quant", "model", ["head",] ["repo", "revision", "sha",] "tensors": {name: {type, rows, cols,
//! offset, size}}}`. The JSON is written last and atomically; it is the "conversion complete" marker.
//!
//! A cache that cannot be used (unparseable or malformed index, another [`VERSION`] or [`LAYOUT_VERSION`], a blob that
//! does not fit the file) is reported as [`CacheError::Stale`], which [`crate::model_weights::ModelWeights::load`]
//! answers by deleting the files and converting again.
//!
//! The Java `Arena` + `MemorySegment` become one read-only mapping ([`Bytes`]); tensors are cheap slices of it that keep
//! the mapping alive, so there is nothing to close.
#![forbid(unsafe_code)]

use crate::cfg;
use indexmap::IndexMap;
use jllm_base::{Error, Result, Value, json};
use jllm_formats::mmap::MappedFile;
use jllm_formats::qtensor::{self, PAGE};
use jllm_formats::{Bytes, QTensor, QType, TensorSource};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Format of the two files themselves (blob layout, index schema).
pub const VERSION: i64 = 1;

/// What the `ModelConverter` puts into a cache: tensor names, which tensors are fused, split or folded and how. Bumped
/// whenever that changes so caches written by an older converter are reconverted instead of being loaded with wrong
/// contents. 1 = caches written before the key existed (they carry no `layout`).
pub const LAYOUT_VERSION: i64 = 2;

/// The format the embedding / LM head is stored in unless asked otherwise; caches of it carry no head tag.
pub const DEFAULT_HEAD: QType = QType::Q8_0;

/// Why a cache could not be opened.
#[derive(Debug)]
pub enum CacheError {
    /// The cache on disk cannot be used as it is; deleting and reconverting it is the remedy (Java
    /// `QuantFile.StaleCacheException`).
    Stale(String),
    /// Anything else: a missing index file, an I/O failure.
    Other(Error),
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CacheError::Stale(m) => f.write_str(m),
            CacheError::Other(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for CacheError {}

impl From<Error> for CacheError {
    fn from(e: Error) -> Self {
        CacheError::Other(e)
    }
}

impl From<std::io::Error> for CacheError {
    fn from(e: std::io::Error) -> Self {
        CacheError::Other(Error::Io(e))
    }
}

impl From<CacheError> for Error {
    fn from(e: CacheError) -> Self {
        match e {
            CacheError::Stale(m) => Error::Io(std::io::Error::other(m)),
            CacheError::Other(e) => e,
        }
    }
}

fn stale<T>(msg: String) -> std::result::Result<T, CacheError> {
    Err(CacheError::Stale(msg))
}

/// One tensor of the index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    /// A [`QType`] name, or `F32`.
    pub r#type: String,
    pub rows: i32,
    pub cols: i32,
    pub offset: i64,
    pub size: i64,
}

impl Entry {
    fn to_json(&self) -> Value {
        Value::obj([
            ("type", Value::from(self.r#type.as_str())),
            ("rows", Value::from(i64::from(self.rows))),
            ("cols", Value::from(i64::from(self.cols))),
            ("offset", Value::from(self.offset)),
            ("size", Value::from(self.size)),
        ])
    }
}

/// Where a cache came from: the repository and revision the model was requested as (recorded as given), and the Hub
/// commit that revision resolved to when it is known. Part of the cache identity: a cache converted from another repo or
/// revision is not reused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Identity {
    pub repo: String,
    pub revision: Option<String>,
    /// The Hub commit, `None` when unknown (local files).
    pub sha: Option<String>,
}

impl Identity {
    /// Parses `repo@revision` (`revision` is `None` without an `@`); `None` for `None`.
    pub fn parse(name: Option<&str>, sha: Option<&str>) -> Option<Identity> {
        let name = name?;
        let sha = sha.map(str::to_string);
        Some(match name.rfind('@') {
            None => Identity { repo: name.to_string(), revision: None, sha },
            Some(at) => Identity { repo: name[..at].to_string(), revision: Some(name[at + 1..].to_string()), sha },
        })
    }

    /// `repo@revision`, the form `ModelWeights::load` compares.
    pub fn name(&self) -> String {
        match &self.revision {
            None => self.repo.clone(),
            Some(r) => format!("{}@{r}", self.repo),
        }
    }

    /// True if `other` names the same repo and revision (the commit is informational).
    pub fn same_as(&self, other: Option<&Identity>) -> bool {
        other.is_some_and(|o| self.name() == o.name())
    }

    fn read(header: &Value) -> Option<Identity> {
        let repo = header.get("repo").and_then(Value::as_str)?;
        Some(Identity {
            repo: repo.to_string(),
            revision: header.get("revision").and_then(Value::as_str).map(str::to_string),
            sha: header.get("sha").and_then(Value::as_str).map(str::to_string),
        })
    }

    /// Adds the present fields to a header map.
    fn write(header: &mut IndexMap<String, Value>, id: Option<&Identity>) {
        let Some(id) = id else { return };
        header.insert("repo".into(), Value::from(id.repo.as_str()));
        if let Some(r) = &id.revision {
            header.insert("revision".into(), Value::from(r.as_str()));
        }
        if let Some(s) = &id.sha {
            header.insert("sha".into(), Value::from(s.as_str()));
        }
    }
}

/// File-name stem of a cache: `jllm-<quant>` for the default (Q8_0) head, `jllm-<quant>-h6k` for a Q6_K head. The head
/// format is part of the cache identity, so a cache converted with one head is never reused for another.
pub fn stem(quant: QType, head: QType) -> String {
    let tag = if head == DEFAULT_HEAD {
        String::new()
    } else if head == QType::Q6_K {
        "-h6k".to_string()
    } else {
        format!("-h{}", head.name().to_lowercase())
    };
    format!("jllm-{}{tag}", quant.name().to_lowercase())
}

/// True if the index and the blob file of this cache both exist.
pub fn exists(dir: &Path, quant: QType, head: QType) -> bool {
    json_path(dir, quant, head).is_file() && bin_path(dir, quant, head).is_file()
}

pub fn bin_path(dir: &Path, quant: QType, head: QType) -> PathBuf {
    dir.join(format!("{}.bin", stem(quant, head)))
}

pub fn json_path(dir: &Path, quant: QType, head: QType) -> PathBuf {
    dir.join(format!("{}.json", stem(quant, head)))
}

/// Sidecar that records the units already written while a conversion is in progress.
pub fn partial_path(dir: &Path, quant: QType, head: QType) -> PathBuf {
    dir.join(format!("{}.partial.json", stem(quant, head)))
}

fn tmp_path(target: &Path) -> PathBuf {
    let mut name = target.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(".tmp");
    target.with_file_name(name)
}

fn delete_if_exists(p: &Path) -> std::io::Result<()> {
    match fs::remove_file(p) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// Removes the cache files of `quant` in `dir` (index, blobs, any resume sidecar and temp files).
pub fn delete(dir: &Path, quant: QType, head: QType) -> Result<()> {
    for p in [json_path(dir, quant, head), bin_path(dir, quant, head), partial_path(dir, quant, head)] {
        delete_if_exists(&p)?;
        delete_if_exists(&tmp_path(&p))?;
    }
    Ok(())
}

/// Writes `content` to `target` atomically: into a sibling `.tmp` file, forced to disk, then renamed over the target, so
/// a crash leaves either the old file or the complete new one.
pub fn write_atomic(target: &Path, content: &str) -> Result<()> {
    let tmp = tmp_path(target);
    {
        let mut f = OpenOptions::new().create(true).write(true).truncate(true).open(&tmp)?;
        f.write_all(content.as_bytes())?;
        f.sync_all()?;
    }
    fs::rename(&tmp, target)?;
    Ok(())
}

/// Rejects an index or sidecar written by another file version or converter layout.
pub fn check_versions(file: &Path, header: &Value) -> std::result::Result<(), CacheError> {
    let version = header.num("version", 0);
    if version != VERSION {
        return stale(format!("{} has cache version {version}, this build reads {VERSION}", file.display()));
    }
    let layout = header.num("layout", 1);
    if layout != LAYOUT_VERSION {
        return stale(format!("{} was written by converter layout {layout}, this build needs {LAYOUT_VERSION}", file.display()));
    }
    Ok(())
}

/// Parses a `{name: {type, rows, cols, offset, size}}` map, rejecting anything malformed.
fn read_index(json: &Path, tensors: Option<&IndexMap<String, Value>>) -> std::result::Result<IndexMap<String, Entry>, CacheError> {
    let Some(tensors) = tensors else { return stale(format!("{} has no \"tensors\" map", json.display())) };
    let mut entries = IndexMap::new();
    for (name, v) in tensors {
        if !matches!(v, Value::Object(_)) {
            return stale(format!("{}: malformed entry for {name}", json.display()));
        }
        entries.insert(
            name.clone(),
            Entry {
                r#type: v.str("type", "?").to_string(),
                rows: v.num("rows", -1) as i32,
                cols: v.num("cols", -1) as i32,
                offset: v.num("offset", -1),
                size: v.num("size", -1),
            },
        );
    }
    Ok(entries)
}

/// Expected byte size of an entry in the file layout, or -1 if its type is unknown (or the entry absurdly large).
fn expected_size(e: &Entry) -> i64 {
    // a negative field is rejected before this is asked; the cap keeps the size arithmetic far from overflow
    if i128::from(e.rows) * i128::from(e.cols) > 1 << 40 {
        return -1;
    }
    let (rows, cols) = (e.rows as usize, e.cols as usize);
    if e.r#type == "F32" {
        return qtensor::align(rows * cols * 4, PAGE) as i64;
    }
    for t in QType::ALL {
        if t.name() == e.r#type {
            return if cols.is_multiple_of(QType::BLOCK) { qtensor::byte_size(t, rows, cols) as i64 } else { -1 };
        }
    }
    -1
}

/// Verifies that an index entry describes a well-formed, in-bounds blob of `file_size` bytes.
fn check_entry(name: &str, e: &Entry, file_size: i64, bin: &Path) -> std::result::Result<(), CacheError> {
    let problem = if e.rows < 0 || e.cols < 0 || e.offset < 0 || e.size < 0 {
        Some("negative field".to_string())
    } else if e.offset % PAGE as i64 != 0 {
        Some("offset is not page aligned".to_string())
    } else if expected_size(e) != e.size {
        Some(format!("size {} does not match {}x{} {}", e.size, e.rows, e.cols, e.r#type))
    } else {
        let end = e.offset.checked_add(e.size).unwrap_or(i64::MAX);
        if end > file_size { Some(format!("extends to {end} but {} has {file_size} bytes", bin.display())) } else { None }
    };
    match problem {
        Some(p) => stale(format!("corrupt jllm cache entry {name}: {p} ({})", bin.display())),
        None => Ok(()),
    }
}

/// An open cache: the mapped `.bin` and the parsed index.
pub struct QuantFile {
    mapped: Bytes,
    entries: IndexMap<String, Entry>,
    identity: Option<Identity>,
}

impl QuantFile {
    /// Maps the cache of `quant` / `head` in `dir`.
    ///
    /// Errors with [`CacheError::Stale`] if the index is unparseable or malformed, was written by another version or
    /// converter layout, or describes blobs the `.bin` does not hold.
    pub fn open(dir: &Path, quant: QType, head: QType) -> std::result::Result<QuantFile, CacheError> {
        let json = json_path(dir, quant, head);
        let header = parse_json(&json)?;
        let entries = read_index(&json, header.map("tensors"))?;
        let bin = bin_path(dir, quant, head);
        if !bin.is_file() {
            return stale(format!("{} is missing", bin.display()));
        }
        let mapped = Bytes::new(Arc::new(MappedFile::open(&bin)?));
        for (name, e) in &entries {
            check_entry(name, e, mapped.len() as i64, &bin)?;
        }
        Ok(QuantFile { mapped, entries, identity: Identity::read(&header) })
    }

    /// The repo / revision / commit recorded at conversion, `None` if the cache was converted from local files.
    pub fn identity(&self) -> Option<&Identity> {
        self.identity.as_ref()
    }

    /// The index in file order.
    pub fn entries(&self) -> &IndexMap<String, Entry> {
        &self.entries
    }

    /// Size of the `.bin` file.
    pub fn byte_size(&self) -> u64 {
        self.mapped.len() as u64
    }

    fn entry(&self, name: &str) -> Result<&Entry> {
        self.entries.get(name).ok_or_else(|| Error::invalid(format!("tensor not in cache: {name}")))
    }
}

fn parse_json(json: &Path) -> std::result::Result<Value, CacheError> {
    let text = match fs::read_to_string(json) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
            return stale(format!("{} is not a valid jllm cache index: {e}", json.display()));
        }
        Err(e) => return Err(e.into()),
    };
    let header = match json::parse(&text) {
        Ok(v @ Value::Object(_)) => v,
        Ok(_) => return stale(format!("{} is not a valid jllm cache index: expected a JSON object", json.display())),
        Err(e) => return stale(format!("{} is not a valid jllm cache index: {e}", json.display())),
    };
    check_versions(json, &header)?;
    Ok(header)
}

impl TensorSource for QuantFile {
    fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// A quantized tensor as a view of the mapped file; `name` must not be an F32 entry (see `floats`).
    fn tensor(&self, name: &str) -> Result<QTensor> {
        let e = self.entry(name)?;
        if e.r#type == "F32" {
            return Err(Error::invalid(format!("{name} is stored as F32, not as a quantized tensor (read it with floats())")));
        }
        let t = QType::ALL.iter().copied().find(|t| t.name() == e.r#type).ok_or_else(|| Error::invalid(format!("No enum constant QType.{}", e.r#type)))?;
        QTensor::view(t, e.rows as usize, e.cols as usize, self.mapped.slice(e.offset as usize, e.size as usize))
    }

    /// An F32 entry copied into a new array.
    fn floats(&self, name: &str) -> Result<Vec<f32>> {
        let e = self.entry(name)?;
        if e.r#type != "F32" {
            return Err(Error::invalid(format!("{name} is {}, not F32 (read it with tensor())", e.r#type)));
        }
        let n = e.rows as usize * e.cols as usize;
        let raw = &self.mapped[e.offset as usize..e.offset as usize + n * 4];
        Ok(raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
    }
}

/// What a sidecar lets a conversion reuse.
struct Resumable {
    units: Vec<String>,
    entries: IndexMap<String, Entry>,
    bytes: u64,
}

/// Streams tensors into a new cache; call [`Writer::finish`] to write the index.
///
/// A conversion is a sequence of units (one layer each). After every unit [`Writer::commit_unit`] forces the data to disk
/// and rewrites the sidecar `jllm-<quant>.partial.json` (`version, layout, quant, model, units, tensors`) atomically, so a
/// crash loses at most the unit in progress. [`Writer::open_or_resume`] picks a consistent sidecar up again: it must come
/// from this file version and converter layout, the recorded units must be a prefix of the planned ones, the recorded
/// entries must form a contiguous, well-formed prefix of the `.bin`, and the `.bin` must hold at least that many bytes (a
/// longer tail from an interrupted unit is truncated). On any doubt the conversion starts over.
///
/// Dropping a writer that was not finished keeps the committed units for a later resume, or removes an empty cache
/// (Java `Writer.close()`).
pub struct Writer {
    quant: QType,
    head: QType,
    bin: PathBuf,
    partial: PathBuf,
    json: PathBuf,
    model: String,
    identity: Option<Identity>,
    /// `None` once finished.
    file: Option<File>,
    index: IndexMap<String, Entry>,
    units: Vec<String>,
    offset: i64,
    /// Byte count covered by the last commit; everything beyond it is discarded on failure.
    committed: i64,
}

impl Writer {
    /// Starts a fresh cache with the default head and no model description, discarding any previous partial conversion.
    pub fn new(dir: &Path, quant: QType) -> Result<Writer> {
        Writer::create(dir, quant, DEFAULT_HEAD, String::new(), None, false)
    }

    fn create(dir: &Path, quant: QType, head: QType, model: String, identity: Option<Identity>, resume: bool) -> Result<Writer> {
        let bin = bin_path(dir, quant, head);
        let partial = partial_path(dir, quant, head);
        let json = json_path(dir, quant, head);
        delete_if_exists(&json)?;
        let file = if !resume {
            delete_if_exists(&partial)?;
            OpenOptions::new().create(true).write(true).truncate(true).open(&bin)?
        } else {
            OpenOptions::new().write(true).open(&bin)?
        };
        Ok(Writer {
            quant,
            head,
            bin,
            partial,
            json,
            model,
            identity,
            file: Some(file),
            index: IndexMap::new(),
            units: Vec::new(),
            offset: 0,
            committed: 0,
        })
    }

    /// Resumes the conversion recorded in the sidecar when it is consistent with `model`, `identity` and
    /// `planned_units`, otherwise starts fresh. [`Writer::completed_units`] tells which units to skip.
    ///
    /// `identity` is where the checkpoint comes from, recorded in the cache; `None` for local files.
    pub fn open_or_resume(dir: &Path, quant: QType, head: QType, model: &str, identity: Option<Identity>, planned_units: &[String]) -> Result<Writer> {
        let Some(r) = inspect(dir, quant, head, model, identity.as_ref(), planned_units) else {
            return Writer::create(dir, quant, head, model.to_string(), identity, false);
        };
        let mut w = Writer::create(dir, quant, head, model.to_string(), identity, true)?;
        let f = w.file.as_mut().expect("just opened");
        if f.metadata()?.len() != r.bytes {
            f.set_len(r.bytes)?;
            f.sync_all()?;
        }
        f.seek(SeekFrom::Start(r.bytes))?;
        w.index = r.entries;
        w.units = r.units;
        w.offset = r.bytes as i64;
        w.committed = r.bytes as i64;
        Ok(w)
    }

    /// Units already written by a previous, interrupted conversion (a prefix of the plan).
    pub fn completed_units(&self) -> &[String] {
        &self.units
    }

    /// Appends a quantized tensor (its whole page-padded buffer).
    pub fn put(&mut self, name: &str, t: &QTensor) -> Result<()> {
        let data = t.data().clone();
        self.write(&data)?;
        self.add(name, t.qtype().name(), t.rows(), t.cols(), data.len() as i64)
    }

    /// Appends a float vector as an `F32` entry of one row, zero-padded to a whole page.
    pub fn put_floats(&mut self, name: &str, v: &[f32]) -> Result<()> {
        let size = qtensor::align(v.len() * 4, PAGE);
        let mut buf = vec![0u8; size];
        for (i, x) in v.iter().enumerate() {
            buf[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
        self.write(&buf)?;
        self.add(name, "F32", 1, v.len(), size as i64)
    }

    fn add(&mut self, name: &str, ty: &str, rows: usize, cols: usize, size: i64) -> Result<()> {
        if self.index.contains_key(name) {
            return Err(Error::invalid(format!("duplicate tensor {name}")));
        }
        self.index.insert(name.to_string(), Entry { r#type: ty.to_string(), rows: rows as i32, cols: cols as i32, offset: self.offset, size });
        self.offset += size;
        Ok(())
    }

    fn write(&mut self, data: &[u8]) -> Result<()> {
        self.file.as_mut().ok_or_else(|| Error::invalid("the cache writer is finished"))?.write_all(data)?;
        Ok(())
    }

    pub fn bytes_written(&self) -> i64 {
        self.offset
    }

    fn index_json(&self) -> Value {
        Value::Object(self.index.iter().map(|(k, e)| (k.clone(), e.to_json())).collect())
    }

    /// Marks everything written so far as unit `unit_id`: data is forced to disk and the sidecar updated.
    pub fn commit_unit(&mut self, unit_id: &str) -> Result<()> {
        self.file.as_mut().ok_or_else(|| Error::invalid("the cache writer is finished"))?.sync_data()?;
        self.units.push(unit_id.to_string());
        self.committed = self.offset;
        let mut side = self.header();
        side.insert("units".into(), Value::array(self.units.iter().map(|u| Value::from(u.as_str()))));
        side.insert("tensors".into(), self.index_json());
        write_atomic(&self.partial, &json::write(&Value::Object(side)))
    }

    /// The common head of the index and the sidecar: versions, quant, model description and identity.
    fn header(&self) -> IndexMap<String, Value> {
        let mut h: IndexMap<String, Value> = IndexMap::new();
        h.insert("version".into(), Value::from(VERSION));
        h.insert("layout".into(), Value::from(LAYOUT_VERSION));
        h.insert("quant".into(), Value::from(self.quant.name()));
        h.insert("model".into(), Value::from(self.model.as_str()));
        if self.head != DEFAULT_HEAD {
            h.insert("head".into(), Value::from(self.head.name())); // absent = Q8_0, so caches of the default head are unchanged
        }
        Identity::write(&mut h, self.identity.as_ref());
        h
    }

    /// Forces the blobs to disk and publishes the index (atomically: it is the "conversion complete" marker).
    pub fn finish(mut self) -> Result<()> {
        if let Some(f) = self.file.take() {
            f.sync_all()?;
        }
        let mut h = self.header();
        h.insert("tensors".into(), self.index_json());
        write_atomic(&self.json, &json::write(&Value::Object(h)))?;
        delete_if_exists(&self.partial)?;
        Ok(())
    }

    /// Without [`Writer::finish`]: keeps the committed units for a later resume, or removes an empty cache.
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }

    fn close_inner(&mut self) -> Result<()> {
        let Some(file) = self.file.take() else { return Ok(()) };
        let keep = self.committed > 0 && self.partial.is_file();
        let r = if keep {
            file.set_len(self.committed as u64).and_then(|()| file.sync_all())
        } else {
            Ok(())
        };
        drop(file);
        if !keep {
            delete_if_exists(&self.bin)?;
            delete_if_exists(&self.partial)?;
        }
        r?;
        Ok(())
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

/// Returns what a sidecar lets us reuse, or `None` (printing why) when the conversion must start over.
fn inspect(dir: &Path, quant: QType, head: QType, model: &str, identity: Option<&Identity>, planned: &[String]) -> Option<Resumable> {
    let partial = partial_path(dir, quant, head);
    let bin = bin_path(dir, quant, head);
    if !partial.is_file() {
        return None;
    }
    let reason = match try_inspect(&partial, &bin, quant, head, model, identity, planned) {
        Ok(Ok(r)) => return Some(r),
        Ok(Err(reason)) => reason,
        Err(e) => e.to_string(),
    };
    eprintln!("Ignoring partial conversion {}: {reason}", partial.file_name().map(|n| n.to_string_lossy()).unwrap_or_default());
    None
}

/// `Ok(Ok(resumable))`, `Ok(Err(reason))` for a sidecar that does not fit, `Err` for an unreadable one.
fn try_inspect(partial: &Path, bin: &Path, quant: QType, head: QType, model: &str, identity: Option<&Identity>, planned: &[String]) -> std::result::Result<std::result::Result<Resumable, String>, CacheError> {
    let side = match json::parse(&fs::read_to_string(partial)?) {
        Ok(v @ Value::Object(_)) => v,
        Ok(_) => return Err(CacheError::Other(Error::invalid("expected a JSON object"))),
        Err(e) => return Err(CacheError::Other(e)),
    };
    check_versions(partial, &side)?;
    let Some(unit_objs) = side.list("units") else {
        return Ok(Err("it was written for a different model or format".into()));
    };
    let recorded = Identity::read(&side);
    if quant.name() != side.str("quant", "")
        || head.name() != side.str("head", DEFAULT_HEAD.name())
        || side.get("model").and_then(Value::as_str) != Some(model)
    {
        return Ok(Err("it was written for a different model or format".into()));
    }
    let identity_ok = match identity {
        None => recorded.is_none(),
        Some(id) => id.same_as(recorded.as_ref()),
    };
    let sha_differs = matches!((identity.and_then(|i| i.sha.as_ref()), recorded.as_ref().and_then(|r| r.sha.as_ref())), (Some(a), Some(b)) if a != b);
    if !identity_ok || sha_differs {
        let what = match &recorded {
            None => "local files".to_string(),
            Some(r) => format!("{}{}", r.name(), r.sha.as_ref().map(|s| format!(" ({s})")).unwrap_or_default()),
        };
        return Ok(Err(format!("it was written for {what}")));
    }
    if !bin.is_file() {
        return Ok(Err(format!("{} is missing", bin.file_name().map(|n| n.to_string_lossy()).unwrap_or_default())));
    }
    let units: Vec<String> = unit_objs.iter().map(|o| if let Value::Str(s) = o { s.clone() } else { cfg::java_to_string(o) }).collect();
    let entries = read_index(partial, side.map("tensors"))?;
    let mut bytes = 0i64;
    for (name, e) in &entries {
        if e.offset != bytes {
            return Err(CacheError::Other(Error::Io(std::io::Error::other(format!("entries are not contiguous at {name}")))));
        }
        check_entry(name, e, i64::MAX, bin)?;
        bytes += e.size;
    }
    if units.is_empty() || units.len() > planned.len() || units[..] != planned[..units.len()] {
        return Ok(Err("its units do not match the conversion plan".into()));
    }
    if (fs::metadata(bin)?.len() as i64) < bytes {
        return Ok(Err(format!("{} is shorter than the {bytes} bytes recorded", bin.file_name().map(|n| n.to_string_lossy()).unwrap_or_default())));
    }
    Ok(Ok(Resumable { units, entries, bytes: bytes as u64 }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seeded(name: &str, rows: usize, cols: usize, q: QType) -> QTensor {
        let seed = name.len() as f32;
        QTensor::quantize(q, rows, cols, &move |r, dst| {
            for (j, d) in dst.iter_mut().enumerate() {
                *d = (((r * 31 + j * 7) % 17) as f32 - 8.0) / 8.0 + seed * 0.001;
            }
        })
        .unwrap()
    }

    #[test]
    fn stems_and_paths() {
        assert_eq!(stem(QType::Q4_0, QType::Q8_0), "jllm-q4_0");
        assert_eq!(stem(QType::Q8_0, QType::Q6_K), "jllm-q8_0-h6k");
        assert_eq!(stem(QType::Q2_K, QType::Q4_0), "jllm-q2_k-hq4_0");
        let d = Path::new("/m");
        assert_eq!(bin_path(d, QType::Q4_0, DEFAULT_HEAD), Path::new("/m/jllm-q4_0.bin"));
        assert_eq!(json_path(d, QType::Q4_0, QType::Q6_K), Path::new("/m/jllm-q4_0-h6k.json"));
        assert_eq!(partial_path(d, QType::Q4_0, DEFAULT_HEAD), Path::new("/m/jllm-q4_0.partial.json"));
    }

    #[test]
    fn identity_parse_and_compare() {
        let a = Identity::parse(Some("org/m@main"), Some("abc")).unwrap();
        assert_eq!((a.repo.as_str(), a.revision.as_deref(), a.sha.as_deref()), ("org/m", Some("main"), Some("abc")));
        assert_eq!(a.name(), "org/m@main");
        let b = Identity::parse(Some("org/m@main"), None).unwrap();
        assert!(a.same_as(Some(&b)), "the commit is informational");
        assert!(!a.same_as(Some(&Identity::parse(Some("org/m"), None).unwrap())));
        assert!(!a.same_as(None));
        assert_eq!(Identity::parse(Some("org/m"), None).unwrap().revision, None);
        assert!(Identity::parse(None, None).is_none());
        // the last @ splits (a revision never contains one)
        assert_eq!(Identity::parse(Some("a@b@c"), None).unwrap().repo, "a@b");
    }

    #[test]
    fn write_then_open_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let q = seeded("w", 3, 64, QType::Q4_0);
        let mut w = Writer::open_or_resume(dir.path(), QType::Q4_0, DEFAULT_HEAD, "desc", Identity::parse(Some("o/m@v1"), Some("sha1")), &[]).unwrap();
        w.put("a.weight", &q).unwrap();
        w.put_floats("n", &[1.0, -2.5, 3.25]).unwrap();
        assert_eq!(w.bytes_written(), (q.data().len() + PAGE) as i64);
        w.finish().unwrap();
        assert!(exists(dir.path(), QType::Q4_0, DEFAULT_HEAD));
        assert!(!partial_path(dir.path(), QType::Q4_0, DEFAULT_HEAD).exists());
        assert!(!tmp_path(&json_path(dir.path(), QType::Q4_0, DEFAULT_HEAD)).exists());

        let f = QuantFile::open(dir.path(), QType::Q4_0, DEFAULT_HEAD).unwrap();
        assert_eq!(f.identity().unwrap().sha.as_deref(), Some("sha1"));
        assert!(f.has("a.weight") && f.has("n") && !f.has("x"));
        let t = f.tensor("a.weight").unwrap();
        assert_eq!((t.qtype(), t.rows(), t.cols()), (QType::Q4_0, 3, 64));
        assert_eq!(t.data().as_slice(), q.data().as_slice());
        assert_eq!(f.floats("n").unwrap(), vec![1.0, -2.5, 3.25]);
        assert!(f.tensor("n").unwrap_err().to_string().contains("stored as F32"));
        assert!(f.floats("a.weight").unwrap_err().to_string().contains("not F32"));
        assert_eq!(f.tensor("zz").unwrap_err().to_string(), "tensor not in cache: zz");
        assert_eq!(f.byte_size(), 2 * PAGE as u64 + (q.data().len() - PAGE) as u64);
        // the index text is exactly what Java writes
        let text = fs::read_to_string(json_path(dir.path(), QType::Q4_0, DEFAULT_HEAD)).unwrap();
        assert!(text.starts_with(r#"{"version":1,"layout":2,"quant":"Q4_0","model":"desc","repo":"o/m","revision":"v1","sha":"sha1","tensors":{"a.weight":{"type":"Q4_0","rows":3,"cols":64,"offset":0,"size":"#), "{text}");
    }

    #[test]
    fn duplicate_names_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let mut w = Writer::new(dir.path(), QType::Q8_0).unwrap();
        w.put_floats("n", &[1.0]).unwrap();
        assert_eq!(w.put_floats("n", &[1.0]).unwrap_err().to_string(), "duplicate tensor n");
    }

    fn write_valid(dir: &Path) {
        let mut w = Writer::open_or_resume(dir, QType::Q8_0, DEFAULT_HEAD, "m", None, &[]).unwrap();
        w.put("w", &seeded("w", 2, 32, QType::Q8_0)).unwrap();
        w.finish().unwrap();
    }

    fn open_err(dir: &Path) -> String {
        match QuantFile::open(dir, QType::Q8_0, DEFAULT_HEAD) {
            Err(CacheError::Stale(m)) => m,
            Err(e) => panic!("not stale: {e}"),
            Ok(_) => panic!("opened"),
        }
    }

    #[test]
    fn stale_caches_are_recognized() {
        let dir = tempfile::tempdir().unwrap();
        let json = json_path(dir.path(), QType::Q8_0, DEFAULT_HEAD);
        write_valid(dir.path());
        let good = fs::read_to_string(&json).unwrap();

        let set = |text: String| fs::write(&json, text).unwrap();
        set(good.replace("\"version\":1", "\"version\":2"));
        assert!(open_err(dir.path()).contains("has cache version 2, this build reads 1"));
        set(good.replace("\"layout\":2", "\"layout\":1"));
        assert!(open_err(dir.path()).contains("was written by converter layout 1, this build needs 2"));
        // a cache from before the key existed carries no layout: layout 1
        set(good.replace("\"layout\":2,", ""));
        assert!(open_err(dir.path()).contains("converter layout 1"));
        set("{not json".into());
        assert!(open_err(dir.path()).contains("is not a valid jllm cache index"));
        set(good.replace("\"tensors\"", "\"tensorz\""));
        assert!(open_err(dir.path()).contains("has no \"tensors\" map"));
        set(r#"{"version":1,"layout":2,"tensors":{"w":5}}"#.into());
        assert!(open_err(dir.path()).contains("malformed entry for w"));
        set(good.replace("\"offset\":0", "\"offset\":32"));
        assert!(open_err(dir.path()).contains("offset is not page aligned"));
        set(good.replace("\"offset\":0", "\"offset\":-16384"));
        assert!(open_err(dir.path()).contains("negative field"));
        set(good.replace("\"rows\":2", "\"rows\":1000"));
        assert!(open_err(dir.path()).contains("does not match 1000x32 Q8_0"));
        set(good.replace("\"type\":\"Q8_0\"", "\"type\":\"Q9\""));
        assert!(open_err(dir.path()).contains("does not match 2x32 Q9"));
        set(good.replace("\"offset\":0", "\"offset\":16384"));
        assert!(open_err(dir.path()).contains("extends to"));
        set(good.clone());
        fs::remove_file(bin_path(dir.path(), QType::Q8_0, DEFAULT_HEAD)).unwrap();
        assert!(open_err(dir.path()).contains("is missing"));
        // a missing index is an ordinary error, not a stale cache
        fs::remove_file(&json).unwrap();
        assert!(matches!(QuantFile::open(dir.path(), QType::Q8_0, DEFAULT_HEAD), Err(CacheError::Other(_))));
    }

    #[test]
    fn delete_removes_everything() {
        let dir = tempfile::tempdir().unwrap();
        write_valid(dir.path());
        for p in [partial_path(dir.path(), QType::Q8_0, DEFAULT_HEAD), tmp_path(&json_path(dir.path(), QType::Q8_0, DEFAULT_HEAD))] {
            fs::write(p, "x").unwrap();
        }
        delete(dir.path(), QType::Q8_0, DEFAULT_HEAD).unwrap();
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
        delete(dir.path(), QType::Q8_0, DEFAULT_HEAD).unwrap(); // nothing left: not an error
    }

    fn units() -> Vec<String> {
        ["embed", "layer.0", "layer.1"].iter().map(|s| s.to_string()).collect()
    }

    /// Writes the first `n` of three units and "crashes" (the writer is leaked so its `Drop` does not clean up, as a
    /// killed process would not).
    fn crash_after(dir: &Path, n: usize, identity: Option<Identity>) {
        let mut w = Writer::open_or_resume(dir, QType::Q8_0, DEFAULT_HEAD, "m", identity, &units()).unwrap();
        for u in units().iter().take(n) {
            w.put(&format!("{u}.w"), &seeded(u, 2, 32, QType::Q8_0)).unwrap();
            w.commit_unit(u).unwrap();
        }
        w.put("tail.w", &seeded("tail", 2, 32, QType::Q8_0)).unwrap(); // an interrupted unit
        std::mem::forget(w);
    }

    #[test]
    fn resume_continues_after_the_committed_units() {
        let dir = tempfile::tempdir().unwrap();
        crash_after(dir.path(), 2, None);
        let bin = bin_path(dir.path(), QType::Q8_0, DEFAULT_HEAD);
        let full = fs::metadata(&bin).unwrap().len();
        let mut w = Writer::open_or_resume(dir.path(), QType::Q8_0, DEFAULT_HEAD, "m", None, &units()).unwrap();
        assert_eq!(w.completed_units(), ["embed", "layer.0"]);
        assert!(full > w.bytes_written() as u64, "the crash left an uncommitted tail");
        assert_eq!(fs::metadata(&bin).unwrap().len(), w.bytes_written() as u64, "the interrupted unit's tail is cut");
        assert_eq!(w.bytes_written() as u64, 2 * seeded("x", 2, 32, QType::Q8_0).data().len() as u64);
        w.put("layer.1.w", &seeded("layer.1", 2, 32, QType::Q8_0)).unwrap();
        w.commit_unit("layer.1").unwrap();
        w.finish().unwrap();
        let f = QuantFile::open(dir.path(), QType::Q8_0, DEFAULT_HEAD).unwrap();
        assert_eq!(f.entries().keys().collect::<Vec<_>>(), ["embed.w", "layer.0.w", "layer.1.w"]);
        assert!(!partial_path(dir.path(), QType::Q8_0, DEFAULT_HEAD).exists());
    }

    #[test]
    fn resume_refuses_what_does_not_fit() {
        let other_units: Vec<String> = ["embed", "other"].iter().map(|s| s.to_string()).collect();
        for (case, model, id, planned) in [
            ("model", "other model", None, units()),
            ("identity", "m", Identity::parse(Some("o/m"), None), units()),
            ("plan", "m", None, other_units),
        ] {
            let dir = tempfile::tempdir().unwrap();
            crash_after(dir.path(), 2, None);
            let w = Writer::open_or_resume(dir.path(), QType::Q8_0, DEFAULT_HEAD, model, id, &planned).unwrap();
            assert!(w.completed_units().is_empty(), "{case} must start over");
            assert_eq!(w.bytes_written(), 0);
        }
        // another commit of the same repo: a different sha is another checkpoint
        let dir = tempfile::tempdir().unwrap();
        crash_after(dir.path(), 1, Identity::parse(Some("o/m@main"), Some("aaa")));
        let w = Writer::open_or_resume(dir.path(), QType::Q8_0, DEFAULT_HEAD, "m", Identity::parse(Some("o/m@main"), Some("bbb")), &units()).unwrap();
        assert!(w.completed_units().is_empty());
        drop(w);
        crash_after(dir.path(), 1, Identity::parse(Some("o/m@main"), Some("aaa")));
        let w = Writer::open_or_resume(dir.path(), QType::Q8_0, DEFAULT_HEAD, "m", Identity::parse(Some("o/m@main"), None), &units()).unwrap();
        assert_eq!(w.completed_units(), ["embed"], "an unknown commit does not contradict a recorded one");
    }

    #[test]
    fn resume_refuses_a_short_bin_and_a_corrupt_sidecar() {
        let dir = tempfile::tempdir().unwrap();
        crash_after(dir.path(), 2, None);
        let bin = bin_path(dir.path(), QType::Q8_0, DEFAULT_HEAD);
        fs::OpenOptions::new().write(true).open(&bin).unwrap().set_len(PAGE as u64).unwrap();
        let w = Writer::open_or_resume(dir.path(), QType::Q8_0, DEFAULT_HEAD, "m", None, &units()).unwrap();
        assert!(w.completed_units().is_empty(), "the bin holds less than the sidecar records");
        drop(w);
        fs::write(partial_path(dir.path(), QType::Q8_0, DEFAULT_HEAD), "{broken").unwrap();
        let w = Writer::open_or_resume(dir.path(), QType::Q8_0, DEFAULT_HEAD, "m", None, &units()).unwrap();
        assert!(w.completed_units().is_empty());
    }

    #[test]
    fn dropping_an_unfinished_writer_cleans_up() {
        let dir = tempfile::tempdir().unwrap();
        let mut w = Writer::open_or_resume(dir.path(), QType::Q8_0, DEFAULT_HEAD, "m", None, &units()).unwrap();
        w.put("embed.w", &seeded("e", 2, 32, QType::Q8_0)).unwrap();
        drop(w); // nothing committed: no cache at all
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);

        let mut w = Writer::open_or_resume(dir.path(), QType::Q8_0, DEFAULT_HEAD, "m", None, &units()).unwrap();
        w.put("embed.w", &seeded("e", 2, 32, QType::Q8_0)).unwrap();
        w.commit_unit("embed").unwrap();
        w.put("half.w", &seeded("h", 2, 32, QType::Q8_0)).unwrap();
        w.close().unwrap(); // committed work is kept for a resume, the uncommitted tail cut
        assert_eq!(fs::metadata(bin_path(dir.path(), QType::Q8_0, DEFAULT_HEAD)).unwrap().len(), seeded("e", 2, 32, QType::Q8_0).data().len() as u64);
        assert!(partial_path(dir.path(), QType::Q8_0, DEFAULT_HEAD).is_file());
        assert!(!json_path(dir.path(), QType::Q8_0, DEFAULT_HEAD).exists(), "no index until finish()");
    }

    #[test]
    fn a_new_writer_removes_the_old_index_first() {
        let dir = tempfile::tempdir().unwrap();
        write_valid(dir.path());
        let _w = Writer::new(dir.path(), QType::Q8_0).unwrap();
        assert!(!json_path(dir.path(), QType::Q8_0, DEFAULT_HEAD).exists(), "a cache being rewritten is not complete");
    }
}
