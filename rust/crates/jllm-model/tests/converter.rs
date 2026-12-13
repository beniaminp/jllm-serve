//! Port of `ConverterTest.java` (the parts that need no real Qwen download): resume after a crash between units, stale
//! caches that are reconverted exactly once, identity and head-format handling, shard release under a low-disk provider
//! when biases live in their own shard, the tensor rank check, duplicate / overlapping safetensors entries. The Java test
//! runs on Qwen3-0.6B and a tiny Qwen3-MoE; here a synthetic Qwen2 checkpoint (written below) plays both roles, and the crash
//! is a provider that fails instead of a halted JVM. The config-default checks of `configs` are in `arch_checks.rs` (M1).
//! The byte-exact comparison with Java is `converter_java.rs`.

use jllm_base::{Error, Result};
use jllm_formats::{QType, SafeTensors};
use jllm_model::Architecture;
use jllm_model::model_converter::{ModelConverter, convert_local};
use jllm_model::model_weights::ModelWeights;
use jllm_model::quant_file::{self, DEFAULT_HEAD, LAYOUT_VERSION, QuantFile};
use jllm_model::shard_provider::{LocalShards, ShardProvider, check_name};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const QWEN2_CONFIG: &str = r#"{"architectures":["Qwen2ForCausalLM"],"model_type":"qwen2","hidden_size":32,"intermediate_size":64,
 "num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"vocab_size":64,
 "rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true,"bos_token_id":0,"eos_token_id":1,
 "max_position_embeddings":64}"#;

type Shapes = Vec<(String, Vec<usize>)>;

/// The tensors of the tiny Qwen2 above, in checkpoint order.
fn qwen2_tensors() -> Shapes {
    let mut t: Shapes = vec![("model.embed_tokens.weight".into(), vec![64, 32])];
    for l in 0..2 {
        let p = format!("model.layers.{l}.");
        for (n, s) in [
            ("input_layernorm.weight", vec![32]),
            ("post_attention_layernorm.weight", vec![32]),
            ("self_attn.q_proj.weight", vec![32, 32]),
            ("self_attn.q_proj.bias", vec![32]),
            ("self_attn.k_proj.weight", vec![16, 32]),
            ("self_attn.k_proj.bias", vec![16]),
            ("self_attn.v_proj.weight", vec![16, 32]),
            ("self_attn.v_proj.bias", vec![16]),
            ("self_attn.o_proj.weight", vec![32, 32]),
            ("mlp.gate_proj.weight", vec![64, 32]),
            ("mlp.up_proj.weight", vec![64, 32]),
            ("mlp.down_proj.weight", vec![32, 64]),
        ] {
            t.push((format!("{p}{n}"), s));
        }
    }
    t.push(("model.norm.weight".into(), vec![32]));
    t
}

/// Deterministic values: a hash of the name seeds a small LCG; norms near 1, weights Gaussian-ish.
fn values(name: &str, shape: &[usize]) -> Vec<f32> {
    let n: usize = shape.iter().product();
    let mut s = name.bytes().fold(0x9E37_79B9_7F4A_7C15u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01B3));
    let norm = name.ends_with("layernorm.weight") || name == "model.norm.weight";
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / (1u64 << 24) as f32; // [0, 1)
            if norm { 1.0 + 0.1 * u } else { (u - 0.5) * 0.4 }
        })
        .collect()
}

/// Writes an F32 safetensors file; `force` overrides the data offsets of one name (to build an overlap).
fn write_st(file: &Path, shapes: &Shapes, force: Option<(&str, u64, u64)>) {
    let mut header = String::from("{");
    let mut data: Vec<u8> = Vec::new();
    for (name, shape) in shapes {
        let v = values(name, shape);
        let (mut begin, mut end) = (data.len() as u64, data.len() as u64 + 4 * v.len() as u64);
        match force {
            Some((n, b, e)) if n == name => (begin, end) = (b, e),
            _ => data.extend(v.iter().flat_map(|x| x.to_le_bytes())),
        }
        if header.len() > 1 {
            header.push(',');
        }
        header.push_str(&format!("\"{name}\":{{\"dtype\":\"F32\",\"shape\":{shape:?},\"data_offsets\":[{begin},{end}]}}").replace(' ', ""));
    }
    header.push('}');
    while header.len() % 8 != 0 {
        header.push(' ');
    }
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend(header.as_bytes());
    out.extend(data);
    std::fs::write(file, out).unwrap();
}

fn write_index(dir: &Path, shard_of: &[(String, String)]) {
    let wm: Vec<String> = shard_of.iter().map(|(k, v)| format!("\"{k}\":\"{v}\"")).collect();
    std::fs::write(dir.join("model.safetensors.index.json"), format!("{{\"metadata\":{{}},\"weight_map\":{{{}}}}}", wm.join(","))).unwrap();
}

/// A checkpoint of two shards: A = embedding and layer 0 (+ layer 1's norms etc. as `in_b` says), B = the rest.
fn two_shards(dir: &Path, in_b: impl Fn(&str) -> bool) {
    std::fs::write(dir.join("config.json"), QWEN2_CONFIG).unwrap();
    let (mut a, mut b, mut map) = (Vec::new(), Vec::new(), Vec::new());
    for (n, s) in qwen2_tensors() {
        let to_b = in_b(&n);
        map.push((n.clone(), if to_b { "model-00002-of-00002.safetensors" } else { "model-00001-of-00002.safetensors" }.to_string()));
        if to_b { &mut b } else { &mut a }.push((n, s));
    }
    write_st(&dir.join("model-00001-of-00002.safetensors"), &a, None);
    write_st(&dir.join("model-00002-of-00002.safetensors"), &b, None);
    write_index(dir, &map);
}

fn sha(p: &Path) -> String {
    let mut h = Sha256::new();
    h.update(std::fs::read(p).unwrap());
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Counts `ensure` / `release`; with `low_disk` deletes released shards (so a read after release fails); `fail_on`
/// makes `ensure` of that shard fail (the crash).
struct Counting {
    dir: PathBuf,
    low_disk: bool,
    fail_on: Option<&'static str>,
    ensured: Mutex<usize>,
    released: Mutex<Vec<String>>,
}

impl Counting {
    fn new(dir: &Path, low_disk: bool, fail_on: Option<&'static str>) -> Counting {
        Counting { dir: dir.to_path_buf(), low_disk, fail_on, ensured: Mutex::new(0), released: Mutex::new(Vec::new()) }
    }
    fn ensured(&self) -> usize {
        *self.ensured.lock().unwrap()
    }
}

impl ShardProvider for Counting {
    fn ensure(&self, file_name: &str) -> Result<PathBuf> {
        *self.ensured.lock().unwrap() += 1;
        if self.fail_on == Some(file_name) {
            return Err(Error::Io(std::io::Error::other("simulated crash")));
        }
        let p = self.dir.join(check_name(&self.dir, file_name)?);
        if !p.is_file() {
            let late = if self.released.lock().unwrap().iter().any(|r| r == file_name) { " (released before its last read)" } else { "" };
            return Err(Error::Io(std::io::Error::other(format!("missing {}{late}", p.display()))));
        }
        Ok(p)
    }
    fn release(&self, file_name: &str) -> Result<()> {
        self.released.lock().unwrap().push(check_name(&self.dir, file_name)?.to_string());
        if self.low_disk {
            let _ = std::fs::remove_file(self.dir.join(file_name));
        }
        Ok(())
    }
    fn commit_sha(&self) -> Option<String> {
        Some("0123abcd".into())
    }
}

fn load(dir: &Path, arch: &Architecture, q: QType, head: QType, p: &dyn ShardProvider, id: Option<&str>) -> Result<ModelWeights> {
    ModelWeights::load_with_head(dir, arch, q, head, p, id, &ModelConverter)
}

fn convert_fails(dir: &Path, q: QType) -> String {
    let _ = quant_file::delete(dir, q, DEFAULT_HEAD);
    let arch = Architecture::load(dir).unwrap();
    convert_local(dir, &arch, q, &LocalShards::new(dir)).err().map(|e| e.to_string()).expect("conversion must fail")
}

#[test]
fn resume_after_a_crash_between_units() {
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    // shard B holds layer 1 and the final norm: the crash happens when layer 1 asks for it
    two_shards(d, |n| n.starts_with("model.layers.1.") || n == "model.norm.weight");
    let arch = Architecture::load(d).unwrap();
    let q = QType::Q4_0;
    let crash = Counting::new(d, false, Some("model-00002-of-00002.safetensors"));
    let e = jllm_model::model_converter::convert(d, &arch, q, DEFAULT_HEAD, &crash, None).unwrap_err();
    assert!(e.to_string().contains("simulated crash"), "{e}");
    let partial = quant_file::partial_path(d, q, DEFAULT_HEAD);
    let side = std::fs::read_to_string(&partial).unwrap();
    assert!(side.contains("\"units\":[\"embed\",\"layer.0\"]"), "sidecar after the crash: {side}");
    assert!(quant_file::bin_path(d, q, DEFAULT_HEAD).is_file() && !quant_file::json_path(d, q, DEFAULT_HEAD).exists(), "bin present, no index");

    // resume: the committed units are skipped, shard A is never opened again, shard B once
    let resumed = Counting::new(d, false, None);
    let w = load(d, &arch, q, DEFAULT_HEAD, &resumed, None).unwrap();
    assert_eq!(w.layers.len(), 2);
    assert_eq!(resumed.ensured(), 1, "only shard B is read by the resumed conversion");
    assert!(!partial.exists(), "sidecar removed after finish");
    let (bin, json) = (sha(&quant_file::bin_path(d, q, DEFAULT_HEAD)), sha(&quant_file::json_path(d, q, DEFAULT_HEAD)));
    drop(w);

    quant_file::delete(d, q, DEFAULT_HEAD).unwrap();
    load(d, &arch, q, DEFAULT_HEAD, &LocalShards::new(d), None).unwrap();
    assert_eq!(sha(&quant_file::bin_path(d, q, DEFAULT_HEAD)), bin, "resumed .bin is byte-identical to a fresh conversion");
    assert_eq!(sha(&quant_file::json_path(d, q, DEFAULT_HEAD)), json, "resumed index equals the fresh one");
}

#[test]
fn stale_caches_are_reconverted_once_and_a_good_one_is_mapped() {
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    two_shards(d, |n| n.starts_with("model.layers.1."));
    let arch = Architecture::load(d).unwrap();
    let q = QType::Q4_0;
    let (bin_p, json_p) = (quant_file::bin_path(d, q, DEFAULT_HEAD), quant_file::json_path(d, q, DEFAULT_HEAD));
    load(d, &arch, q, DEFAULT_HEAD, &LocalShards::new(d), None).unwrap();
    let hash = sha(&bin_p);
    assert!(std::fs::read_dir(d).unwrap().all(|f| !f.unwrap().file_name().to_string_lossy().ends_with(".tmp")), "no .tmp files after finish");
    let good = std::fs::read_to_string(&json_p).unwrap();

    let reconverted = |what: &str, bad: String| {
        std::fs::write(&json_p, bad).unwrap();
        let p = Counting::new(d, false, None);
        load(d, &arch, q, DEFAULT_HEAD, &p, None).unwrap();
        assert!(p.ensured() > 0 && sha(&bin_p) == hash, "{what}: reconverted, same bytes");
        assert_eq!(std::fs::read_to_string(&json_p).unwrap(), good, "{what}: same index");
    };
    // 1. another layout version (open() names it)
    let old = good.replace(&format!("\"layout\":{LAYOUT_VERSION}"), "\"layout\":1");
    std::fs::write(&json_p, &old).unwrap();
    let stale = QuantFile::open(d, q, DEFAULT_HEAD).err().map(|e| e.to_string()).unwrap();
    assert!(stale.contains("layout 1"), "{stale}");
    reconverted("layout mismatch", old);
    // 2. unparseable index
    reconverted("unparseable index", format!("{{\"version\":1,\"layout\":{LAYOUT_VERSION},\"tensors\":{{\"x\":"));
    // 3. a tensor the config needs is missing from the index
    let at = good.find("\"model.layers.0.self_attn.k_proj.bias\"").unwrap();
    let end = at + good[at..].find("},").unwrap() + 2;
    reconverted("missing tensor", format!("{}{}", &good[..at], &good[end..]));
    // 4. an index entry that does not fit the .bin
    reconverted("corrupt entry", good.replacen("\"rows\":64", "\"rows\":65", 1));
    // 5. a good cache is not reconverted
    let p = Counting::new(d, false, None);
    load(d, &arch, q, DEFAULT_HEAD, &p, None).unwrap();
    assert_eq!(p.ensured(), 0, "valid cache is mapped without conversion");
}

#[test]
fn identity_is_recorded_and_checked() {
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    two_shards(d, |_| false);
    let arch = Architecture::load(d).unwrap();
    let q = QType::Q8_0;
    let name = "org/tiny-qwen2@main";
    let a = Counting::new(d, false, None);
    load(d, &arch, q, DEFAULT_HEAD, &a, Some(name)).unwrap();
    let header = std::fs::read_to_string(quant_file::json_path(d, q, DEFAULT_HEAD)).unwrap();
    assert!(a.ensured() > 0 && header.contains("\"repo\":\"org/tiny-qwen2\"") && header.contains("\"revision\":\"main\"") && header.contains("\"sha\":\"0123abcd\""), "{header}");
    let f = QuantFile::open(d, q, DEFAULT_HEAD).unwrap();
    assert_eq!(f.identity().unwrap().name(), name);
    drop(f);
    for (what, id, converts) in [("same identity", Some(name), false), ("none given", None, false), ("other revision", Some("org/tiny-qwen2@refs/pr/1"), true), ("other repo", Some("someone-else/model@refs/pr/1"), true)] {
        let p = Counting::new(d, false, None);
        load(d, &arch, q, DEFAULT_HEAD, &p, id).unwrap();
        assert_eq!(p.ensured() > 0, converts, "{what}");
    }
    let header = std::fs::read_to_string(quant_file::json_path(d, q, DEFAULT_HEAD)).unwrap();
    assert!(header.contains("\"repo\":\"someone-else/model\""), "recorded after the last reconversion: {header}");
}

#[test]
fn head_format_is_part_of_the_cache_name() {
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    two_shards(d, |_| false);
    let arch = Architecture::load(d).unwrap();
    let q = QType::Q4_0;
    let w = load(d, &arch, q, DEFAULT_HEAD, &LocalShards::new(d), None).unwrap();
    assert_eq!(w.embed.qtype(), QType::Q8_0, "default head is Q8_0");
    drop(w);
    let (bin8, json8) = (quant_file::bin_path(d, q, DEFAULT_HEAD), quant_file::json_path(d, q, DEFAULT_HEAD));
    let (h8, i8) = (sha(&bin8), std::fs::read_to_string(&json8).unwrap());
    assert!(!i8.contains("\"head\"") && bin8.file_name().unwrap() == "jllm-q4_0.bin");
    assert!(!quant_file::exists(d, q, QType::Q6_K));

    let p = Counting::new(d, false, None);
    let w = load(d, &arch, q, QType::Q6_K, &p, None).unwrap();
    assert!(w.embed.qtype() == QType::Q6_K && w.lm_head.qtype() == QType::Q6_K);
    assert_eq!(w.decoder_layer(0).wo.qtype(), QType::Q4_0, "the layers stay Q4_0");
    drop(w);
    assert!(p.ensured() > 0 && quant_file::bin_path(d, q, QType::Q6_K).file_name().unwrap() == "jllm-q4_0-h6k.bin");
    assert_eq!((sha(&bin8), std::fs::read_to_string(&json8).unwrap()), (h8, i8.clone()), "the Q8_0-head cache is untouched");
    assert!(std::fs::read_to_string(quant_file::json_path(d, q, QType::Q6_K)).unwrap().contains("\"head\":\"Q6_K\""));
    let again = Counting::new(d, false, None);
    load(d, &arch, q, QType::Q6_K, &again, None).unwrap();
    assert_eq!(again.ensured(), 0, "valid Q6_K-head cache is mapped without conversion");

    // a Q8_0-head file posing as the Q6_K-head cache is detected by its embedding type and replaced
    std::fs::copy(&bin8, quant_file::bin_path(d, q, QType::Q6_K)).unwrap();
    std::fs::copy(&json8, quant_file::json_path(d, q, QType::Q6_K)).unwrap();
    let wrong = Counting::new(d, false, None);
    let w = load(d, &arch, q, QType::Q6_K, &wrong, None).unwrap();
    assert_eq!(w.embed.qtype(), QType::Q6_K);
    assert!(wrong.ensured() > 0, "wrong-head cache: reconverted");
}

#[test]
fn low_disk_provider_releases_a_shard_after_its_last_read() {
    // shard B holds layer 0's o_proj and layer 1's q/k/v biases only. A converter whose unit inputs omit the biases
    // counts one read for B, releases (deletes) it after layer 0 and then fails to read layer 1's biases.
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    two_shards(d, |n| n == "model.layers.0.self_attn.o_proj.weight" || (n.starts_with("model.layers.1.") && n.ends_with(".bias")));
    let arch = Architecture::load(d).unwrap();
    let p = Counting::new(d, true, None);
    let w = load(d, &arch, QType::Q8_0, DEFAULT_HEAD, &p, None).unwrap();
    let l1 = w.decoder_layer(1);
    assert_eq!(l1.gqa().unwrap().bq.as_deref().unwrap(), values("model.layers.1.self_attn.q_proj.bias", &[32]).as_slice(), "layer 1 biases converted from shard B");
    assert_eq!(l1.gqa().unwrap().bv.as_deref().unwrap(), values("model.layers.1.self_attn.v_proj.bias", &[16]).as_slice());
    assert_eq!((w.decoder_layer(0).wo.rows(), w.decoder_layer(0).wo.cols()), (32, 32), "layer 0 o_proj converted from shard B");
    assert_eq!(*p.released.lock().unwrap(), ["model-00002-of-00002.safetensors", "model-00001-of-00002.safetensors"], "B after its last read in layer 1, then A");
    assert!(!d.join("model-00001-of-00002.safetensors").exists() && !d.join("model-00002-of-00002.safetensors").exists());
    assert_eq!(p.ensured(), 2, "each shard opened exactly once");
}

#[test]
fn a_tensor_of_the_wrong_rank_is_rejected() {
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    std::fs::write(d.join("config.json"), QWEN2_CONFIG).unwrap();
    let mut all = qwen2_tensors();
    all.iter_mut().find(|(n, _)| n == "model.layers.1.self_attn.q_proj.weight").unwrap().1 = vec![2, 16, 32]; // same numel
    write_st(&d.join("model.safetensors"), &all, None);
    let msg = convert_fails(d, QType::Q8_0);
    assert!(msg.contains("2-D") && msg.contains("q_proj"), "{msg}");
    assert!(!quant_file::exists(d, QType::Q8_0, DEFAULT_HEAD), "no cache left after the failed conversion");

    let mut all = qwen2_tensors();
    all.iter_mut().find(|(n, _)| n == "model.layers.0.mlp.up_proj.weight").unwrap().1 = vec![64, 32, 1];
    write_st(&d.join("model.safetensors"), &all, None);
    let msg = convert_fails(d, QType::Q8_0);
    assert!(msg.contains("2-D") && msg.contains("up_proj"), "{msg}");
}

#[test]
fn a_missing_tensor_and_a_bad_shard_name_are_reported() {
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    std::fs::write(d.join("config.json"), QWEN2_CONFIG).unwrap();
    let mut all = qwen2_tensors();
    all.retain(|(n, _)| n != "model.layers.1.mlp.down_proj.weight");
    write_st(&d.join("model.safetensors"), &all, None);
    assert!(convert_fails(d, QType::Q8_0).contains("tensor not found in checkpoint: model.layers.1.mlp.down_proj.weight"));
    std::fs::write(d.join("model.safetensors.index.json"), r#"{"weight_map":{"a":"../x.safetensors"}}"#).unwrap();
    assert!(convert_fails(d, QType::Q8_0).contains("invalid shard file name"));
}

#[test]
fn duplicate_names_and_overlapping_offsets_are_rejected() {
    let tmp = tempfile::tempdir().unwrap();
    let d = tmp.path();
    let one: Shapes = vec![("a".into(), vec![4, 32]), ("b".into(), vec![32])];
    let two: Shapes = vec![("b".into(), vec![32]), ("c".into(), vec![32])];
    write_st(&d.join("model-00001-of-00002.safetensors"), &one, None);
    write_st(&d.join("model-00002-of-00002.safetensors"), &two, None);
    write_index(d, &[("a".into(), "model-00001-of-00002.safetensors".into()), ("b".into(), "model-00001-of-00002.safetensors".into()), ("c".into(), "model-00002-of-00002.safetensors".into())]);
    let msg = SafeTensors::open(d).err().map(|e| e.to_string()).unwrap();
    assert!(msg.contains("duplicate tensor b") && msg.contains("also in"), "{msg}");
    // one file whose second tensor's bytes overlap the first's
    write_st(&d.join("overlap.safetensors"), &one, Some(("b", 64, 192)));
    let msg = SafeTensors::open(&d.join("overlap.safetensors")).err().map(|e| e.to_string()).unwrap();
    assert!(msg.contains("overlap"), "{msg}");
}
