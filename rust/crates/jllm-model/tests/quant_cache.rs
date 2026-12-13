//! M3 against the Java build: caches written by Java 21 (`QuantFile.Writer`, `ModelConverter`) open here, and the same
//! tensors written by the Rust `Writer` give byte-identical files. Fixtures: `fixtures/model/cache/`:
//!
//! * `synthetic/complete`: a finished cache of five tensors in all four engine formats (Q6_K head, `-h6k` file names,
//!   identity with a commit) made by a Java harness from a deterministic row function (the same one as `seeded` below);
//!   `synthetic/partial`: the same conversion killed (`halt`) in its third unit: the `.bin` with an uncommitted tail and
//!   the `.partial.json` sidecar.
//! * `llama-q4`: what Java's `ModelConverter` writes for a tiny random Llama (`scripts/make-tiny-model.py llama
//!   --vocab 128`, quant q4, head q8, identity `org/tiny-llama@main`) with its `config.json`.

use jllm_base::{Error, Result};
use jllm_formats::{QTensor, QType, TensorSource};
use jllm_model::Architecture;
use jllm_model::model_weights::{Converter, ModelWeights, NoConverter};
use jllm_model::quant_file::{self, CacheError, DEFAULT_HEAD, Identity, QuantFile, Writer};
use jllm_model::shard_provider::{LocalShards, ShardProvider};
use std::cell::Cell;
use std::fs;
use std::path::{Path, PathBuf};

fn fixture(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/model/cache").join(rel)
}

fn copy_dir(from: &Path, to: &Path) {
    for e in fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        fs::copy(e.path(), to.join(e.file_name())).unwrap();
    }
}

fn seeded(name: &str, rows: usize, cols: usize, q: QType) -> QTensor {
    let seed = name.len() as f32;
    QTensor::quantize(q, rows, cols, &move |r, dst| {
        for (j, d) in dst.iter_mut().enumerate() {
            *d = (((r * 31 + j * 7) % 17) as f32 - 8.0) / 8.0 + seed * 0.001;
        }
    })
    .unwrap()
}

const MODEL: &str = "SynthModel dim=256 layers=1";

fn units() -> Vec<String> {
    ["embed", "layer.0", "final"].iter().map(|s| s.to_string()).collect()
}

fn identity() -> Option<Identity> {
    Identity::parse(Some("org/tiny@main"), Some("0123456789abcdef0123456789abcdef01234567"))
}

fn norm() -> Vec<f32> {
    (0..100).map(|i| 1.0 + i as f32 * 0.01).collect()
}

/// The Java harness's tensors, written by the Rust `Writer`; stops after unit `upto` units (3 = finished).
fn write_synthetic(dir: &Path, w: &mut Writer, skip_units: usize) {
    let _ = dir;
    if skip_units < 1 {
        w.put("model.embed_tokens.weight", &seeded("model.embed_tokens.weight", 4, 256, QType::Q6_K)).unwrap();
        w.commit_unit("embed").unwrap();
    }
    if skip_units < 2 {
        w.put("model.layers.0.q.weight", &seeded("model.layers.0.q.weight", 4, 64, QType::Q4_0)).unwrap();
        w.put("model.layers.0.k.weight", &seeded("model.layers.0.k.weight", 4, 64, QType::Q8_0)).unwrap();
        w.put("model.layers.0.x.weight", &seeded("model.layers.0.x.weight", 2, 512, QType::Q2_K)).unwrap();
        w.put_floats("model.layers.0.input_layernorm.weight", &norm()).unwrap();
        w.commit_unit("layer.0").unwrap();
    }
    w.put_floats("model.norm.weight", &norm()).unwrap();
    w.commit_unit("final").unwrap();
}

#[test]
fn rust_writer_is_byte_identical_to_java() {
    let dir = tempfile::tempdir().unwrap();
    let mut w = Writer::open_or_resume(dir.path(), QType::Q4_0, QType::Q6_K, MODEL, identity(), &units()).unwrap();
    write_synthetic(dir.path(), &mut w, 0);
    w.finish().unwrap();
    for name in ["jllm-q4_0-h6k.bin", "jllm-q4_0-h6k.json"] {
        let java = fs::read(fixture("synthetic/complete").join(name)).unwrap();
        let rust = fs::read(dir.path().join(name)).unwrap();
        assert_eq!(java.len(), rust.len(), "{name}: size");
        assert!(java == rust, "{name}: bytes differ from the Java cache");
    }
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2, "no sidecar or temp file is left");
}

#[test]
fn java_cache_opens_with_the_expected_tensors() {
    let f = QuantFile::open(&fixture("synthetic/complete"), QType::Q4_0, QType::Q6_K).unwrap();
    assert_eq!(f.identity(), identity().as_ref());
    assert_eq!(f.entries().len(), 6);
    for (name, rows, cols, q) in [
        ("model.embed_tokens.weight", 4, 256, QType::Q6_K),
        ("model.layers.0.q.weight", 4, 64, QType::Q4_0),
        ("model.layers.0.k.weight", 4, 64, QType::Q8_0),
        ("model.layers.0.x.weight", 2, 512, QType::Q2_K),
    ] {
        let t = f.tensor(name).unwrap();
        assert_eq!((t.qtype(), t.rows(), t.cols()), (q, rows, cols), "{name}");
        // Java's quantizer and Rust's agree on these bytes (they are what the byte-identical write above relies on)
        assert!(t.data().as_slice() == seeded(name, rows, cols, q).data().as_slice(), "{name}");
    }
    assert_eq!(f.floats("model.norm.weight").unwrap(), norm());
    assert_eq!(f.floats("model.layers.0.input_layernorm.weight").unwrap(), norm());
    // the head tag is part of the file name: the default-head cache of the same quant does not exist
    assert!(!quant_file::exists(&fixture("synthetic/complete"), QType::Q4_0, DEFAULT_HEAD));
}

#[test]
fn rust_resumes_a_cache_java_was_killed_writing() {
    let dir = tempfile::tempdir().unwrap();
    copy_dir(&fixture("synthetic/partial"), dir.path());
    let bin = quant_file::bin_path(dir.path(), QType::Q4_0, QType::Q6_K);
    assert_eq!(fs::metadata(&bin).unwrap().len(), 98304, "the Java bin has the uncommitted tail");
    let mut w = Writer::open_or_resume(dir.path(), QType::Q4_0, QType::Q6_K, MODEL, identity(), &units()).unwrap();
    assert_eq!(w.completed_units(), ["embed", "layer.0"]);
    assert_eq!(w.bytes_written(), 81920);
    assert_eq!(fs::metadata(&bin).unwrap().len(), 81920, "the tail of the interrupted unit is cut");
    write_synthetic(dir.path(), &mut w, 2);
    w.finish().unwrap();
    for name in ["jllm-q4_0-h6k.bin", "jllm-q4_0-h6k.json"] {
        assert!(fs::read(fixture("synthetic/complete").join(name)).unwrap() == fs::read(dir.path().join(name)).unwrap(), "{name}");
    }
    assert!(!quant_file::partial_path(dir.path(), QType::Q4_0, QType::Q6_K).exists());
}

#[test]
fn a_resume_for_another_checkpoint_starts_over() {
    let dir = tempfile::tempdir().unwrap();
    copy_dir(&fixture("synthetic/partial"), dir.path());
    let other = Identity::parse(Some("org/tiny@main"), Some("ffffffffffffffffffffffffffffffffffffffff"));
    let w = Writer::open_or_resume(dir.path(), QType::Q4_0, QType::Q6_K, MODEL, other, &units()).unwrap();
    assert!(w.completed_units().is_empty(), "another commit of the same revision");
}

fn arch_of(dir: &Path) -> Architecture {
    Architecture::load(dir).unwrap()
}

#[test]
fn model_weights_open_a_java_converted_cache_without_converting() {
    let dir = tempfile::tempdir().unwrap();
    copy_dir(&fixture("llama-q4"), dir.path());
    let arch = arch_of(dir.path());
    // NoConverter fails if load tries to convert: the Java cache is used as it is
    let w = ModelWeights::load_with_head(dir.path(), &arch, QType::Q4_0, DEFAULT_HEAD, &LocalShards::new(dir.path()), Some("org/tiny-llama@main"), &NoConverter).unwrap();
    let c = arch.core();
    assert_eq!((w.embed.rows(), w.embed.cols(), w.embed.qtype()), (c.vocab_size, c.dim, QType::Q8_0));
    assert_eq!((w.lm_head.rows(), w.lm_head.cols()), (c.vocab_size, c.dim));
    assert_eq!(w.layers.len(), 2);
    assert_eq!(w.final_norm.len(), c.dim);
    assert!(w.decoder().is_ok() && w.mamba_arch().is_err() && w.hybrid().is_err() && w.qwen3_next().is_err());
    assert_eq!(w.byte_size(), 376832);
    assert_eq!(w.decoder_layer(1).wo.qtype(), QType::Q4_0);
    assert!(w.mtp.is_none());
    // an identity-free load (local files) accepts it too
    ModelWeights::load(dir.path(), &arch, QType::Q4_0, &LocalShards::new(dir.path()), &NoConverter).unwrap();
}

#[test]
fn rewriting_a_java_cache_with_the_rust_writer_is_byte_identical() {
    let dir = tempfile::tempdir().unwrap();
    copy_dir(&fixture("llama-q4"), dir.path());
    let arch = arch_of(dir.path());
    let src = QuantFile::open(dir.path(), QType::Q4_0, DEFAULT_HEAD).unwrap();
    let out = tempfile::tempdir().unwrap();
    // the model description string is the architecture's canonical one: it must be what Java wrote
    let header: jllm_base::Value = jllm_base::json::parse(&fs::read_to_string(quant_file::json_path(dir.path(), QType::Q4_0, DEFAULT_HEAD)).unwrap()).unwrap();
    assert_eq!(header.str("model", ""), arch.to_string());
    let mut w = Writer::open_or_resume(out.path(), QType::Q4_0, DEFAULT_HEAD, &arch.to_string(), Identity::parse(Some("org/tiny-llama@main"), None), &["all".to_string()]).unwrap();
    for (name, e) in src.entries() {
        if e.r#type == "F32" {
            w.put_floats(name, &src.floats(name).unwrap()).unwrap();
        } else {
            w.put(name, &src.tensor(name).unwrap()).unwrap();
        }
    }
    w.finish().unwrap();
    for ext in ["bin", "json"] {
        let name = format!("jllm-q4_0.{ext}");
        assert!(fs::read(dir.path().join(&name)).unwrap() == fs::read(out.path().join(&name)).unwrap(), "{name}");
    }
}

/// Stands in for `ModelConverter`: "converts" by copying a Java cache into the model directory, or, for the failure
/// cases, a cache that is wrong.
struct CopyConverter {
    from: PathBuf,
    calls: Cell<usize>,
    /// Break the copy after the first call so the second attempt fails (a converter that writes the wrong thing).
    always_bad: bool,
}

impl Converter for CopyConverter {
    fn convert(&self, dir: &Path, _: &Architecture, quant: QType, head: QType, _: &dyn ShardProvider, _: Option<&str>) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        assert_eq!((quant, head), (QType::Q4_0, DEFAULT_HEAD));
        copy_dir(&self.from, dir);
        if self.always_bad {
            let p = quant_file::json_path(dir, quant, head);
            let t = fs::read_to_string(&p).unwrap();
            fs::write(&p, t.replace("\"layout\":2", "\"layout\":7")).unwrap();
        }
        Ok(())
    }
}

fn converter(always_bad: bool) -> CopyConverter {
    CopyConverter { from: fixture("llama-q4"), calls: Cell::new(0), always_bad }
}

#[test]
fn a_missing_cache_is_converted_once() {
    let dir = tempfile::tempdir().unwrap();
    fs::copy(fixture("llama-q4/config.json"), dir.path().join("config.json")).unwrap();
    let arch = arch_of(dir.path());
    let c = converter(false);
    ModelWeights::load(dir.path(), &arch, QType::Q4_0, &LocalShards::new(dir.path()), &c).unwrap();
    assert_eq!(c.calls.get(), 1);
    // and an ordinary missing converter says what is missing
    let none = tempfile::tempdir().unwrap();
    let e = ModelWeights::load(none.path(), &arch, QType::Q4_0, &LocalShards::new(none.path()), &NoConverter).err().unwrap();
    assert!(matches!(e, Error::Unsupported(_)) && e.to_string().contains("WP M4"), "{e}");
}

#[test]
#[allow(clippy::type_complexity)]
fn a_stale_cache_is_deleted_and_converted_again() {
    // another converter layout, a broken index, another repo, tensors of another config: each is reconverted exactly once
    let mutate: Vec<(&str, Box<dyn Fn(&Path)>, Option<&str>)> = vec![
        ("layout", Box::new(|d| patch_json(d, |t| t.replace("\"layout\":2", "\"layout\":1"))), Some("org/tiny-llama@main")),
        ("index", Box::new(|d| fs::write(quant_file::json_path(d, QType::Q4_0, DEFAULT_HEAD), "{oops").unwrap()), Some("org/tiny-llama@main")),
        ("repo", Box::new(|_| {}), Some("org/other@main")),
        ("revision", Box::new(|_| {}), Some("org/tiny-llama@v2")),
        ("local files vs repo", Box::new(|d| patch_json(d, |t| t.replace(",\"repo\":\"org/tiny-llama\",\"revision\":\"main\"", ""))), Some("org/tiny-llama@main")),
        ("missing tensor", Box::new(|d| patch_json(d, |t| t.replace("model.norm.weight", "model.norm.weightX"))), None),
        ("head type", Box::new(|d| patch_json(d, |t| t.replacen("\"type\":\"Q8_0\"", "\"type\":\"Q4_0\"", 1))), None),
    ];
    for (case, break_it, identity) in mutate {
        let dir = tempfile::tempdir().unwrap();
        copy_dir(&fixture("llama-q4"), dir.path());
        break_it(dir.path());
        let arch = arch_of(dir.path());
        let c = converter(false);
        let w = ModelWeights::load_with_head(dir.path(), &arch, QType::Q4_0, DEFAULT_HEAD, &LocalShards::new(dir.path()), identity, &c);
        // "repo" / "revision": the converter copies the same Java cache again, whose identity is still org/tiny-llama@main
        // so the second attempt cannot satisfy the request: that is the "freshly converted" error, after one conversion
        match case {
            "repo" | "revision" => {
                let e = w.err().unwrap().to_string();
                assert!(e.contains("the freshly converted cache") && e.contains("it was converted from org/tiny-llama@main"), "{case}: {e}");
            }
            _ => {
                w.unwrap_or_else(|e| panic!("{case}: {e}"));
            }
        }
        assert_eq!(c.calls.get(), 1, "{case}");
    }
}

fn patch_json(dir: &Path, f: impl Fn(String) -> String) {
    let p = quant_file::json_path(dir, QType::Q4_0, DEFAULT_HEAD);
    let t = fs::read_to_string(&p).unwrap();
    let n = f(t.clone());
    assert_ne!(t, n, "the patch did nothing");
    fs::write(&p, n).unwrap();
}

#[test]
fn a_fresh_conversion_that_does_not_fit_is_an_error_not_a_loop() {
    let dir = tempfile::tempdir().unwrap();
    fs::copy(fixture("llama-q4/config.json"), dir.path().join("config.json")).unwrap();
    let arch = arch_of(dir.path());
    let c = converter(true);
    let e = ModelWeights::load(dir.path(), &arch, QType::Q4_0, &LocalShards::new(dir.path()), &c).err().unwrap().to_string();
    assert!(e.starts_with("the freshly converted cache ") && e.contains("was written by converter layout 7"), "{e}");
    assert_eq!(c.calls.get(), 1);
}

#[test]
fn a_config_the_cache_was_not_written_for_is_stale() {
    let dir = tempfile::tempdir().unwrap();
    copy_dir(&fixture("llama-q4"), dir.path());
    let cfg = fs::read_to_string(dir.path().join("config.json")).unwrap().replace("\"hidden_size\": 128", "\"hidden_size\": 64");
    let arch = Architecture::parse_text(&cfg).unwrap();
    let c = converter(false);
    // the converter hands back the same (128 wide) cache, so the second attempt reports the mismatch with the hint
    let e = ModelWeights::load(dir.path(), &arch, QType::Q4_0, &LocalShards::new(dir.path()), &c).err().unwrap().to_string();
    assert!(e.starts_with("the freshly converted cache ") && e.contains("do not match config") && e.contains("(stale cache)"), "{e}");
    assert_eq!(c.calls.get(), 1);
}

#[test]
fn open_reports_stale_and_other_errors_apart() {
    let dir = tempfile::tempdir().unwrap();
    assert!(matches!(QuantFile::open(dir.path(), QType::Q4_0, DEFAULT_HEAD), Err(CacheError::Other(_))));
}
