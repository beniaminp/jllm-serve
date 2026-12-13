//! G1: `GgufModel` and the metadata mapping, the parts of `GgufModelTest`, `GgufFamiliesCheck` and `GgufArchSmoke` that
//! need no backend: every file opens and loads as `ModelWeights` with all shape checks, the metadata -> architecture
//! mapping (rope scaling, Mistral by name, sliding window, partial rotary, rejections with their messages), requantizing
//! policy, split gate / up pairs, the tokenizer and the real Qwen3-0.6B files (skipped when absent).

mod common;

use common::gguf_writer::GgufWriter;
use jllm_formats::{GgmlType, QType};
use jllm_model::gguf::GgufModel;
use jllm_model::scaling::Scaling;
use jllm_model::{Architecture, Attention};
use std::path::{Path, PathBuf};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

fn files_in(dir: &str) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = match std::fs::read_dir(fixtures().join(dir)) {
        Ok(d) => d.map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "gguf")).collect(),
        Err(_) => Vec::new(),
    };
    v.sort();
    v
}

// ------------------------------------------------------------------ every file loads (GgufArchSmoke without backends)

#[test]
fn every_family_file_loads_as_weights() {
    let mut files = files_in("golden/tiny");
    files.extend(files_in("golden/gguf-families"));
    files.extend(files_in("cache/gguf-families"));
    files.sort();
    files.dedup_by_key(|p| p.file_name().map(|n| n.to_owned()));
    assert!(files.len() >= 19, "fixtures missing: {}", files.len());
    for p in &files {
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        let g = GgufModel::open(p).unwrap_or_else(|e| panic!("{name}: {e}"));
        let w = g.weights().unwrap_or_else(|e| panic!("{name}: {e}"));
        let c = w.arch.core();
        assert_eq!(w.layers.len(), c.layers, "{name}");
        assert_eq!((w.embed.rows(), w.embed.cols()), (c.vocab_size, c.dim), "{name}");
        assert_eq!(w.final_norm.len(), c.dim, "{name}");
        assert_eq!(w.byte_size(), g.file().byte_size());
        assert!(!g.describe().is_empty());
        // the tokenizer of a HfToGguf model is a byte-level BPE the file describes
        if !name.starts_with("tiny-") && g.file().has("tokenizer.ggml.tokens") {
            g.tokenizer().unwrap_or_else(|e| panic!("{name}: tokenizer: {e}"));
        }
    }
}

#[test]
fn the_hybrids_have_their_mtp_free_layers_and_experts() {
    let p = fixtures().join("golden/gguf-families/qwen35moe.gguf");
    let g = GgufModel::open(&p).unwrap();
    assert!(matches!(g.architecture(), Architecture::Qwen3Next(_)));
    let w = g.weights().unwrap();
    assert!(w.qwen3_next().is_ok() && w.decoder().is_err());
    assert!(w.mtp.is_none(), "this file has no nextn block");
    assert_eq!(g.resolved().config.get("jllm_gguf_tiled_value_heads").and_then(|v| v.as_bool()), Some(true));
    let g = GgufModel::open(&fixtures().join("golden/gguf-families/qwen3nextmoe.gguf")).unwrap();
    assert!(g.resolved().config.get("jllm_gguf_tiled_value_heads").is_none(), "Qwen3-Next keeps grouped value heads");
}

#[test]
fn llama_files_use_interleaved_rope_and_others_do_not() {
    let l = GgufModel::open(&fixtures().join("golden/gguf-families/llama.gguf")).unwrap();
    assert!(l.architecture().core().description.contains("rope=interleaved/32"), "{}", l.architecture());
    let q = GgufModel::open(&fixtures().join("golden/tiny/tiny-qwen3-q8_0.gguf")).unwrap();
    assert!(!q.architecture().core().description.contains("interleaved"));
    assert_eq!(q.architecture().core().model_type, "qwen3");
}

// ------------------------------------------------------------------ formats, split pairs, requantizing

#[test]
fn a_dense_gate_and_up_become_a_split_pair() {
    let g = GgufModel::open(&fixtures().join("golden/tiny/tiny-qwen3-q4_0.gguf")).unwrap();
    let w = g.weights().unwrap();
    let l = w.decoder_layer(0);
    let jllm_model::weights::MlpWeights::Dense(d) = &l.mlp else { panic!("dense") };
    assert!(d.gate_up.is_split() && d.gate_up.interleave() == 0);
    assert_eq!(d.gate_up.qtype(), QType::Q4_0G);
    assert_eq!(d.gate_up.rows(), 2 * d.down.cols());
    assert_eq!(d.gate_up.first().unwrap().rows(), d.down.cols());
}

#[test]
fn f32_matrices_are_requantized_and_f16_follows_the_backend_default() {
    // F32 files: every matrix becomes Q8_0
    let g = GgufModel::open(&fixtures().join("golden/tiny/tiny-qwen3-f32.gguf")).unwrap();
    let w = g.weights().unwrap();
    assert_eq!(w.embed.qtype(), QType::Q8_0);
    assert_eq!(w.decoder_layer(0).wo.qtype(), QType::Q8_0);
    // F16: viewed in place by default, requantized for the CPU backend
    let mut g = GgufModel::open(&fixtures().join("golden/tiny/tiny-qwen3-f16.gguf")).unwrap();
    assert_eq!(g.weights().unwrap().decoder_layer(0).wo.qtype(), QType::F16);
    assert_eq!(g.for_backend(true), vec![GgmlType::F16]);
    assert_eq!(g.weights().unwrap().decoder_layer(0).wo.qtype(), QType::Q8_0);
    assert!(g.for_backend(false).is_empty());
    assert_eq!(g.weights().unwrap().decoder_layer(0).wo.qtype(), QType::F16);
    let mut g = GgufModel::open(&fixtures().join("golden/tiny/tiny-qwen3-bf16.gguf")).unwrap();
    assert_eq!(g.for_backend(true), vec![GgmlType::BF16]);
    // a file of in-place types has nothing to report
    let mut g = GgufModel::open(&fixtures().join("golden/tiny/tiny-qwen3-q8_0.gguf")).unwrap();
    assert!(g.for_backend(true).is_empty());
}

#[test]
fn tied_and_untied_embeddings() {
    let tied = GgufModel::open(&fixtures().join("golden/tiny/tiny-qwen3-f32-tied.gguf")).unwrap();
    assert!(tied.architecture().core().tied_embeddings);
    let w = tied.weights().unwrap();
    assert_eq!(w.embed.data().as_ptr(), w.lm_head.data().as_ptr(), "the head is the embedding");
    let untied = GgufModel::open(&fixtures().join("golden/tiny/tiny-qwen3-f32.gguf")).unwrap();
    assert!(!untied.architecture().core().tied_embeddings);
}

// ------------------------------------------------------------------ metadata mapping (GgufModelTest.metadata / malformed)

/// A llama GGUF of 8 heads x 64 dims, 1 layer, only the embedding as a tensor (enough to resolve the architecture).
fn llama_meta(name: Option<&str>) -> GgufWriter {
    let mut w = GgufWriter::new().str("general.architecture", "llama");
    if let Some(n) = name {
        w = w.str("general.name", n);
    }
    w.u32("llama.block_count", 1)
        .u32("llama.embedding_length", 512)
        .u32("llama.feed_forward_length", 1024)
        .u32("llama.attention.head_count", 8)
        .u32("llama.attention.head_count_kv", 2)
        .u32("llama.context_length", 4096)
        .f32("llama.rope.freq_base", 500000.0)
        .f32("llama.attention.layer_norm_rms_epsilon", 1e-5)
        .f32_tensor("token_embd.weight", &[512, 96], &vec![0.0; 512 * 96])
}

fn model_of(dir: &Path, file: &str, w: GgufWriter) -> GgufModel {
    let p = dir.join(file);
    w.write(&p);
    GgufModel::open(&p).unwrap_or_else(|e| panic!("{file}: {e}"))
}

fn decoder_of(m: &GgufModel) -> &jllm_model::Decoder {
    m.architecture().as_decoder().expect("a decoder")
}

fn expect_fail(dir: &Path, file: &str, w: GgufWriter, contains: &str) {
    let p = dir.join(file);
    w.write(&p);
    let e = GgufModel::open(&p).err().unwrap_or_else(|| panic!("{file}: expected an error")).to_string();
    assert!(e.contains(contains), "{file}: '{e}' should contain '{contains}'");
}

#[test]
fn metadata_to_architecture() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    // Llama 3.x: llama.cpp stores the scaled frequencies as rope_freqs.weight, computed by the converter's formula
    let (hd, base) = (64usize, 500000f64);
    let freqs: Vec<f32> = (0..hd / 2)
        .map(|i| {
            let f = 1.0 / base.powf((2.0 * i as f64) / hd as f64);
            let wavelen = 2.0 * std::f64::consts::PI / f;
            let (low, high) = (8192.0, 8192.0 / 4.0);
            if wavelen < high {
                1.0
            } else if wavelen > low {
                8.0
            } else {
                let smooth = (8192.0 / wavelen - 1.0) / 3.0;
                (1.0 / ((1.0 - smooth) / 8.0 + smooth)) as f32
            }
        })
        .collect();
    let m = model_of(d, "l3.gguf", llama_meta(None).f32_tensor("rope_freqs.weight", &[(hd / 2) as i64], &freqs));
    let dec = decoder_of(&m);
    let sc = &dec.rope_tables[0].scaling;
    assert!(matches!(sc, Scaling::Llama3 { factor, low_freq_factor, high_freq_factor, original_max_positions } if *factor == 8.0 && *low_freq_factor == 1.0 && *high_freq_factor == 4.0 && *original_max_positions == 8192), "{sc:?}");
    let desc = &dec.core.description;
    assert!(desc.contains("rope=llama3x8.0") && desc.contains("rope=interleaved/64"), "{desc}");
    let Attention::Gqa(g) = dec.attention() else { panic!("gqa") };
    assert_eq!((g.heads, g.kv_heads, g.head_dim), (8, 2, 64), "head dim defaults to dim / heads");

    let mut other = freqs.clone();
    other[3] *= 1.5;
    let m = model_of(d, "lr.gguf", llama_meta(None).f32_tensor("rope_freqs.weight", &[(hd / 2) as i64], &other));
    let sc = &decoder_of(&m).rope_tables[0].scaling;
    assert!(matches!(sc, Scaling::LongRope { .. }), "another rope_freqs table becomes a longrope table: {sc:?}");
    let inv = jllm_model::rope::inv_freq_of(&decoder_of(&m).rope_tables[0], 4096);
    let want = 1.0 / (f64::from(other[3]) * base.powf(6.0 / hd as f64));
    assert!((inv[3] - want).abs() < 1e-12 * want, "the table divides the frequencies, as ggml's freq_factors do");
    assert_eq!(jllm_model::rope::amplitude(sc), 1.0);

    let m = model_of(d, "lin.gguf", llama_meta(None).str("llama.rope.scaling.type", "linear").f32("llama.rope.scaling.factor", 4.0));
    assert!(matches!(&decoder_of(&m).rope_tables[0].scaling, Scaling::Linear { factor } if *factor == 4.0));
    assert_eq!(model_of(d, "mis.gguf", llama_meta(Some("Mistral-7B-Instruct"))).architecture().core().model_type, "mistral", "mistral by name");
    let m = model_of(d, "sw.gguf", llama_meta(None).u32("llama.attention.sliding_window", 4096));
    assert!(m.architecture().core().model_type == "mistral" && m.architecture().core().description.contains("window=4096"), "{}", m.architecture());
    let m = model_of(d, "rot.gguf", llama_meta(None).u32("llama.rope.dimension_count", 32).u32("llama.attention.key_length", 64));
    assert!(m.architecture().core().description.contains("rope=interleaved/32"), "partial rotary: {}", m.architecture());
    let c = m.architecture().core();
    assert!(c.vocab_size == 96 && c.tied_embeddings, "vocab from token_embd rows, tied without output.weight");
    // yarn keys
    let m = model_of(d, "yarn.gguf", llama_meta(None).str("llama.rope.scaling.type", "yarn").f32("llama.rope.scaling.factor", 4.0).u32("llama.rope.scaling.original_context_length", 1024));
    assert!(matches!(&decoder_of(&m).rope_tables[0].scaling, Scaling::Yarn { factor, original_max_positions, .. } if *factor == 4.0 && *original_max_positions == 1024));
}

#[test]
fn rejections_say_why() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    expect_fail(d, "bad.gguf", llama_meta(None).str("llama.rope.scaling.type", "unknown-scaling"), "unsupported rope scaling type 'unknown-scaling'");
    expect_fail(
        d,
        "perlayer.gguf",
        GgufWriter::new()
            .str("general.architecture", "llama")
            .u32("llama.block_count", 2)
            .u32("llama.embedding_length", 512)
            .i32s("llama.attention.head_count", &[8, 8])
            .f32_tensor("token_embd.weight", &[512, 96], &vec![0.0; 512 * 96]),
        "per-layer array",
    );
    expect_fail(d, "noembd.gguf", GgufWriter::new().str("general.architecture", "llama").u32("llama.block_count", 1), "no llama.embedding_length");
    expect_fail(d, "noarch.gguf", GgufWriter::new().u32("x", 1), "general.architecture");
    expect_fail(d, "olmo2.gguf", GgufWriter::new().str("general.architecture", "olmo2"), "unsupported GGUF architecture 'olmo2'");
    expect_fail(d, "nemotron-moe.gguf", GgufWriter::new().str("general.architecture", "nemotron_h_moe"), "mixture-of-experts layers are not implemented");
    expect_fail(
        d,
        "jamba-irregular.gguf",
        GgufWriter::new()
            .str("general.architecture", "jamba")
            .u32("jamba.block_count", 6)
            .u32("jamba.embedding_length", 64)
            .u32("jamba.attention.head_count", 4)
            .i32s("jamba.attention.head_count_kv", &[0, 2, 2, 0, 0, 2])
            .f32_tensor("token_embd.weight", &[64, 96], &vec![0.0; 64 * 96]),
        "are not every n-th layer",
    );
    expect_fail(
        d,
        "granite-noshared.gguf",
        GgufWriter::new()
            .str("general.architecture", "granitehybrid")
            .u32("granitehybrid.block_count", 2)
            .u32("granitehybrid.embedding_length", 64)
            .u32("granitehybrid.attention.head_count", 4)
            .i32s("granitehybrid.attention.head_count_kv", &[0, 2])
            .u32("granitehybrid.feed_forward_length", 32)
            .u32("granitehybrid.expert_count", 4)
            .u32("granitehybrid.expert_used_count", 2)
            .f32_tensor("token_embd.weight", &[64, 96], &vec![0.0; 64 * 96]),
        "without a shared expert",
    );
    // a model whose layer tensors are missing resolves but does not load, and names the llama.cpp tensor
    let p = d.join("notensors.gguf");
    GgufWriter::new()
        .str("general.architecture", "llama")
        .u32("llama.block_count", 1)
        .u32("llama.embedding_length", 64)
        .u32("llama.attention.head_count", 4)
        .u32("llama.feed_forward_length", 96)
        .f32_tensor("token_embd.weight", &[64, 96], &vec![0.0; 64 * 96])
        .write(&p);
    let g = GgufModel::open(&p).unwrap();
    let e = g.weights().err().expect("missing layer tensors").to_string();
    assert!(e.contains("blk.0.") && e.starts_with("notensors.gguf: ") && !e.contains("(stale cache)"), "{e}");
    // not a GGUF at all
    std::fs::write(d.join("junk.gguf"), b"not a gguf file at all").unwrap();
    assert!(GgufModel::open(&d.join("junk.gguf")).is_err());
}

#[test]
fn model_names_in_the_file_find_the_original_repo_and_template_mismatches() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let repo = |key: &str, v: &str| model_of(d, "r.gguf", llama_meta(None).str(key, v)).original_repo();
    assert_eq!(repo("general.base_model.0.repo_url", "https://huggingface.co/meta-llama/Llama-3.1-8B"), Some("meta-llama/Llama-3.1-8B".into()));
    assert_eq!(repo("general.source.url", " http://www.huggingface.co/a/b/blob/main/x "), Some("a/b".into()));
    assert_eq!(repo("general.source.huggingface.repository", "Qwen/Qwen3-0.6B"), Some("Qwen/Qwen3-0.6B".into()));
    assert_eq!(repo("general.source.url", "https://example.com/a/b"), None);
    assert_eq!(model_of(d, "none.gguf", llama_meta(None)).original_repo(), None);
    // llama's built-in template uses <|start_header_id|>
    let w = |t: &str| model_of(d, "t.gguf", llama_meta(None).str("tokenizer.chat_template", t)).chat_template_warning();
    assert_eq!(w("{{ '<|start_header_id|>' }}"), None);
    let warn = w("{{ messages }}").expect("a warning");
    assert!(warn.contains("<|start_header_id|>") && warn.contains("built-in 'llama' template"), "{warn}");
    assert_eq!(model_of(d, "nt.gguf", llama_meta(None)).chat_template_warning(), None);
}

// ------------------------------------------------------------------ the tokenizer

#[test]
fn tokenizer_from_the_file() {
    let g = GgufModel::open(&fixtures().join("golden/gguf-families/llama.gguf")).unwrap();
    let t = g.tokenizer().unwrap();
    let ids = t.encode("hello");
    assert!(!ids.is_empty());
    assert_eq!(t.decode(&ids), "hello");
    // a file with no vocabulary
    let dir = tempfile::tempdir().unwrap();
    let m = model_of(dir.path(), "novocab.gguf", llama_meta(None));
    let e = m.tokenizer().err().unwrap();
    assert!(e.to_string().contains("no tokenizer.ggml.tokens"), "{e}");
}

// ------------------------------------------------------------------ the real Qwen3-0.6B files

#[test]
fn real_qwen3_files() {
    let mut seen = 0;
    for name in ["Q8_0", "Q4_0", "Q4_K_M", "Q6_K"] {
        let p = fixtures().join(format!("cache/models/Qwen3-0.6B-{name}.gguf"));
        if !p.is_file() {
            eprintln!("skipping {name}: {} is not here", p.display());
            continue;
        }
        seen += 1;
        let g = GgufModel::open(&p).unwrap();
        let c = g.architecture().core();
        assert_eq!((c.layers, c.dim, c.vocab_size, c.model_type.as_str()), (28, 1024, 151936, "qwen3"), "{name}");
        assert!(c.tied_embeddings, "Qwen3-0.6B ties its embeddings");
        let w = g.weights().unwrap();
        assert!(w.embed.qtype().is_gguf() || w.embed.qtype() == QType::Q6_K, "{name}: the embedding is used in place, not {}", w.embed.qtype());
        assert_eq!(w.embed.data().as_ptr(), w.lm_head.data().as_ptr(), "{name}: tied");
        assert_eq!(w.layers.len(), 28);
        assert_eq!(c.eos_token_ids, vec![151645], "{name}");
        let t = g.tokenizer().unwrap();
        assert_eq!(t.decode(&t.encode("Hello, world!")), "Hello, world!");
        assert!(g.describe().starts_with("Qwen3 0.6B Base (qwen3,") || g.describe().contains("qwen3,"), "{}", g.describe());
        assert!(g.chat_template_warning().is_none());
    }
    if seen == 0 {
        eprintln!("no real Qwen3 file is here (fixtures/cache/models); only the tiny files were checked");
    }
}
