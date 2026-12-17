//! Port of `diffusion/Checkpoint.java` and `diffusion/Loader.java`: the tensors and `config.json` of one component
//! folder of a diffusers repository (`unet/`, `vae/`, `text_encoder/` ...), and the reader that loads named tensors
//! onto an [`Ops`] device.
//!
//! The half-precision variant (`*.fp16.safetensors`) is preferred when present because it is half the size; a sharded
//! component (`*.safetensors.index.json`) is read shard by shard in name order. The Rust port keeps the mapped tensor
//! views of `SafeTensors` in a map instead of a `LinkedHashMap` of the file's tensors.

#![forbid(unsafe_code)]

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use jllm_base::{Error, Result, Value, json};
use jllm_formats::SafeTensors;
use jllm_formats::safetensors::{Tensor as StTensor, read_weight_map};

use super::ops::{Kind, Ops, Tensor};
use crate::javamath::io_err;

/// The tensors and config of one component folder (Java `Checkpoint`).
pub struct Checkpoint {
    pub dir: PathBuf,
    pub config: Value,
    files: Vec<PathBuf>,
    tensors: HashMap<String, StTensor>,
}

impl Checkpoint {
    /// Opens `dir` with the diffusers stem (`diffusion_pytorch_model`) or the transformers stem (`model`).
    pub fn open(dir: &Path, stem: &str) -> Result<Checkpoint> {
        let cfg_file = dir.join("config.json");
        let config = if cfg_file.is_file() {
            let text = fs::read_to_string(&cfg_file)?;
            json::parse(&text)?
        } else {
            json::parse("{}")?
        };
        let mut ckpt = Checkpoint {
            dir: dir.to_path_buf(),
            config,
            files: Vec::new(),
            tensors: HashMap::new(),
        };
        ckpt.load(stem)?;
        Ok(ckpt)
    }

    fn load(&mut self, stem: &str) -> Result<()> {
        for variant in [".fp16", ""] {
            let single = self.dir.join(format!("{stem}{variant}.safetensors"));
            if single.is_file() {
                self.add(&single)?;
                return Ok(());
            }
            let index = self.dir.join(format!("{stem}{variant}.safetensors.index.json"));
            if index.is_file() {
                let map = read_weight_map(&index)?;
                let shards: BTreeSet<String> = map.values().cloned().collect();
                for shard in shards {
                    self.add(&self.dir.join(shard))?;
                }
                return Ok(());
            }
        }
        Err(io_err(format!(
            "no {stem}[.fp16].safetensors (or index) in {}",
            self.dir.display()
        )))
    }

    fn add(&mut self, f: &Path) -> Result<()> {
        let st = SafeTensors::open(f)?;
        for (name, t) in st.tensors() {
            self.tensors.insert(name.clone(), t.clone());
        }
        self.files.push(f.to_path_buf());
        Ok(())
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// The `.safetensors` files the tensors were read from (one, or the shards in name order).
    pub fn files(&self) -> &[PathBuf] {
        &self.files
    }

    pub fn get(&self, name: &str) -> Result<&StTensor> {
        self.tensors.get(name).ok_or_else(|| {
            Error::invalid(format!("tensor {name} is not in {}", self.dir.display()))
        })
    }

    pub fn tensors(&self) -> &HashMap<String, StTensor> {
        &self.tensors
    }

    /// Total bytes of the tensors as stored.
    pub fn bytes(&self) -> u64 {
        self.tensors
            .values()
            .map(|t| (t.numel() * t.dtype.bytes()) as u64)
            .sum()
    }

    // ------------------------------------------------------------------ config helpers

    pub fn get_int(&self, key: &str, def: i32) -> i32 {
        self.config.num(key, i64::from(def)) as i32
    }

    pub fn get_double(&self, key: &str, def: f64) -> f64 {
        self.config.dbl(key, def)
    }

    pub fn get_string<'a>(&'a self, key: &str, def: &'a str) -> &'a str {
        self.config.str(key, def)
    }

    pub fn get_string_opt<'a>(&'a self, key: &str) -> Option<&'a str> {
        self.config.get(key).and_then(Value::as_str)
    }

    /// Java `config.get(key) != null`: a key that is present with JSON `null` counts as absent.
    pub fn has_config(&self, key: &str) -> bool {
        matches!(self.config.get(key), Some(v) if !v.is_null())
    }

    pub fn get_bool(&self, key: &str, def: bool) -> bool {
        self.config.bool(key, def)
    }

    /// A config value that is an int or a list of ints, as `n` entries (an int is repeated).
    pub fn get_int_list(&self, key: &str, n: usize, def: i32) -> Vec<i32> {
        match self.config.get(key) {
            Some(Value::Array(l)) => (0..n)
                .map(|i| {
                    let v = l
                        .get(i.min(l.len().saturating_sub(1)))
                        .and_then(Value::as_i64)
                        .unwrap_or(i64::from(def));
                    v as i32
                })
                .collect(),
            Some(v) if v.as_i64().is_some() => {
                let x = v.as_i64().unwrap_or(i64::from(def)) as i32;
                vec![x; n]
            }
            _ => vec![def; n],
        }
    }

    /// The entries of a config list of ints (or a single int as a one-entry list).
    pub fn get_int_array(&self, key: &str, def: &[i32]) -> Vec<i32> {
        match self.config.get(key) {
            Some(Value::Array(l)) => l
                .iter()
                .map(|v| v.as_i64().unwrap_or(0) as i32)
                .collect(),
            Some(v) if v.as_i64().is_some() => vec![v.as_i64().unwrap_or(0) as i32],
            _ => def.to_vec(),
        }
    }

    pub fn get_string_list(&self, key: &str) -> Vec<String> {
        match self.config.get(key) {
            Some(Value::Array(l)) => l
                .iter()
                .map(|o| match o {
                    Value::Str(s) => s.clone(),
                    other => json::write(other),
                })
                .collect(),
            _ => Vec::new(),
        }
    }
}

/// Reads named tensors of a checkpoint onto an [`Ops`] device (Java `Loader`). The Java class remembers the tensors
/// to free them on `close`; Rust tensors own their storage and drop with their owner.
pub struct Loader<'a> {
    pub ops: &'a dyn Ops,
    pub ckpt: &'a Checkpoint,
}

impl<'a> Loader<'a> {
    pub fn new(ops: &'a dyn Ops, ckpt: &'a Checkpoint) -> Loader<'a> {
        Loader { ops, ckpt }
    }

    pub fn has(&self, name: &str) -> bool {
        self.ckpt.has(name)
    }

    pub fn vec(&self, name: &str) -> Result<Tensor> {
        self.ops.weight(self.ckpt.get(name)?, Kind::Vector)
    }

    pub fn lin(&self, name: &str) -> Result<Tensor> {
        self.ops.weight(self.ckpt.get(name)?, Kind::Linear)
    }

    pub fn conv(&self, name: &str) -> Result<Tensor> {
        self.ops.weight(self.ckpt.get(name)?, Kind::Conv)
    }

    /// The vector if the checkpoint has it, else `None` (a layer without bias).
    pub fn opt_vec(&self, name: &str) -> Result<Option<Tensor>> {
        if self.ckpt.has(name) {
            Ok(Some(self.vec(name)?))
        } else {
            Ok(None)
        }
    }
}
