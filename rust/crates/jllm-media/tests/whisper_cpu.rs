//! Whisper on the CPU (work package A2) against the Java 21 engine and against the numpy reference, and the
//! `WhisperCpu` assertions of `src/test/java/org/robomiri/jllm/AudioTest.java` (`tinyWhisper`).
//!
//! * `fixtures/media/whisper-tiny/`: a random Whisper (d 64, 2 + 2 layers, 4 heads, vocab 100) made by
//!   `rust/xtask/py/make_tiny_whisper.py`. `java-*.f32` are the Java `WhisperCpu` outputs on it (a harness of the
//!   scratchpad that compiles copies of the Java classes, docs/15-whisper.md §15.8); `numpy-*.f32` the reference.
//! * the repository's `src/test/resources/audio/tiny-whisper` (d 32, 2 + 2 layers, 2 heads, vocab 400) with
//!   `tiny-whisper-ref.json`: the inputs and the transformers outputs AudioTest uses. Read in place, not copied.
//!
//! Tolerances: the differential checks use 1e-4 relative to the largest reference value (the requirement of the work
//! package); the AudioTest checks keep its absolute tolerance of 2e-4 for the CPU.

use std::fs;
use std::path::{Path, PathBuf};

use jllm_base::Value;
use jllm_base::json;
use jllm_media::audio::{WhisperConfig, WhisperCpu, WhisperNet, WhisperSession, WhisperWeights};

fn fixture(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures").join(rel)
}

fn repo_audio(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../src/test/resources/audio")
        .join(rel)
}

fn read_f32(path: &Path) -> Vec<f32> {
    fs::read(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// `[rows][cols]` of a JSON array of arrays of numbers.
fn matrix(v: &Value) -> Vec<Vec<f32>> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|row| {
            row.as_array()
                .expect("row")
                .iter()
                .map(|x| x.as_f64().expect("number") as f32)
                .collect()
        })
        .collect()
}

/// Largest absolute difference of `got` and `want`, which must be within `rel` of the largest value of `want`.
fn assert_relative(got: &[f32], want: &[f32], rel: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(0f64, |m, &v| m.max((v as f64).abs()));
    let worst = got
        .iter()
        .zip(want)
        .fold(0f64, |m, (&a, &b)| m.max((a as f64 - b as f64).abs()));
    assert!(
        worst <= rel * scale,
        "{what}: max abs diff {worst} exceeds {rel} x {scale}"
    );
}

/// The `[80][100]` mel input of the tiny fixture (row-major float32 on disk).
struct TinyFixture {
    dir: PathBuf,
    mel: Vec<Vec<f32>>,
    tokens: Vec<usize>,
}

fn tiny_fixture() -> Option<TinyFixture> {
    let dir = fixture("media/whisper-tiny");
    if !dir.join("model.safetensors").is_file() {
        eprintln!(
            "skipped: {} is missing (run rust/xtask/py/make_tiny_whisper.py)",
            dir.display()
        );
        return None;
    }
    let flat = read_f32(&dir.join("mel.f32"));
    let frames = flat.len() / 80;
    let mel = (0..80).map(|m| flat[m * frames..(m + 1) * frames].to_vec()).collect();
    let manifest = json::parse(&fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    let tokens = manifest
        .get("tokens")
        .and_then(|t| t.as_array())
        .expect("tokens in manifest")
        .iter()
        .map(|t| t.as_i64().expect("token") as usize)
        .collect();
    Some(TinyFixture { dir, mel, tokens })
}

fn net(dir: &Path) -> WhisperCpu {
    WhisperCpu::new(WhisperWeights::load(dir).expect("load the checkpoint"), 4)
}

/// The decoder logits of `tokens` token by token (the KV cache path), `[n][vocab]`.
fn logits_token_by_token(s: &mut dyn WhisperSession, tokens: &[usize], vocab: usize) -> Vec<f32> {
    let mut all = vec![0f32; tokens.len() * vocab];
    let mut row = vec![0f32; vocab];
    for i in 0..tokens.len() {
        s.decode(&tokens[i..i + 1], i, &mut row).unwrap();
        all[i * vocab..(i + 1) * vocab].copy_from_slice(&row);
    }
    all
}

// ------------------------------------------------------------------ differential: the tiny checkpoint

#[test]
fn encoder_output_matches_java_and_numpy() {
    let Some(f) = tiny_fixture() else { return };
    let w = net(&f.dir);
    let s = w.encode(&f.mel).unwrap();
    let got = s.encoder_output().to_vec();
    assert_relative(
        &got,
        &read_f32(&f.dir.join("java-encoder.f32")),
        1e-4,
        "encoder vs Java",
    );
    assert_relative(
        &got,
        &read_f32(&f.dir.join("numpy-encoder.f32")),
        1e-4,
        "encoder vs numpy",
    );
    assert_eq!(got.len(), 50 * 64);
}

#[test]
fn logits_token_by_token_match_java_and_numpy() {
    let Some(f) = tiny_fixture() else { return };
    let w = net(&f.dir);
    let vocab = w.config().vocab;
    let mut s = w.encode(&f.mel).unwrap();
    let got = logits_token_by_token(&mut *s, &f.tokens, vocab);
    assert_relative(&got, &read_f32(&f.dir.join("java-logits.f32")), 1e-4, "logits vs Java");
    assert_relative(
        &got,
        &read_f32(&f.dir.join("numpy-logits.f32")),
        1e-4,
        "logits vs numpy",
    );
}

#[test]
fn the_whole_prefix_in_one_call_and_in_two_calls_equal_the_token_by_token_rows() {
    let Some(f) = tiny_fixture() else { return };
    let w = net(&f.dir);
    let vocab = w.config().vocab;
    let n = f.tokens.len();
    let want = read_f32(&f.dir.join("java-logits.f32"));
    let mut s = w.encode(&f.mel).unwrap();
    let mut last = vec![0f32; vocab];
    s.decode(&f.tokens, 0, &mut last).unwrap();
    assert_relative(&last, &want[(n - 1) * vocab..], 1e-4, "one call, last row");
    // the cache keeps the first three positions; the next call appends three (pos = 3)
    let mut s2 = w.encode(&f.mel).unwrap();
    let mut row = vec![0f32; vocab];
    s2.decode(&f.tokens[..3], 0, &mut row).unwrap();
    s2.decode(&f.tokens[3..], 3, &mut row).unwrap();
    assert_relative(&row, &want[(n - 1) * vocab..], 1e-4, "two calls, last row");
}

#[test]
fn cross_attention_rows_are_probabilities_over_the_encoder_positions() {
    let Some(f) = tiny_fixture() else { return };
    let w = net(&f.dir);
    let mut s = w.encode(&f.mel).unwrap();
    let probs = s.cross_attention(&f.tokens, &[(0, 0), (1, 3)]).unwrap();
    assert_eq!(probs.len(), 2);
    for p in &probs {
        assert_eq!(p.len(), f.tokens.len() * 50);
        for t in 0..f.tokens.len() {
            let row: f32 = p[t * 50..(t + 1) * 50].iter().sum();
            assert!((row - 1.0).abs() < 1e-4, "query {t} sums to {row}");
        }
    }
}

#[test]
fn bad_inputs_are_argument_errors_not_panics() {
    let Some(f) = tiny_fixture() else { return };
    let w = net(&f.dir);
    let vocab = w.config().vocab;
    let target = w.config().target_pos;
    let err = w.encode(&f.mel[..79]).err().expect("80 mel bins expected");
    assert_eq!(err.to_string(), "mel must be 80 x 100, got 79 x 100");
    let mut s = w.encode(&f.mel).unwrap();
    let mut logits = vec![0f32; vocab];
    let e = s.decode(&[1, 2], target - 1, &mut logits).unwrap_err();
    assert_eq!(
        e.to_string(),
        format!("decoder positions {}..{} exceed {target}", target - 1, target + 1)
    );
    let e = s.decode(&[vocab], 0, &mut logits).unwrap_err();
    assert_eq!(
        e.to_string(),
        format!("token {vocab} is outside the vocabulary of {vocab}")
    );
    assert!(w.name().starts_with("cpu ("));
}

#[test]
fn the_config_is_read_from_the_checkpoint_directory() {
    let Some(f) = tiny_fixture() else { return };
    let text = fs::read_to_string(f.dir.join("config.json")).unwrap();
    let cfg = WhisperConfig::parse(&json::parse(&text).unwrap()).unwrap();
    assert_eq!(cfg, *net(&f.dir).config());
    assert!(jllm_media::audio::whisper_weights::is_whisper(&f.dir));
}

// ------------------------------------------------------------------ AudioTest.tinyWhisper (WhisperCpu checks)

#[test]
fn audiotest_tiny_whisper_cpu_checks() {
    let dir = repo_audio("tiny-whisper");
    let ref_path = repo_audio("tiny-whisper-ref.json");
    if !dir.join("model.safetensors").is_file() || !ref_path.is_file() {
        eprintln!("skipped: src/test/resources/audio/tiny-whisper is not in this checkout");
        return;
    }
    let r = json::parse(&fs::read_to_string(&ref_path).unwrap()).unwrap();
    let mel = matrix(r.get("mel").unwrap());
    assert_eq!((mel.len(), mel[0].len()), (80, 100));
    let enc_ref = matrix(r.get("encoder").unwrap());
    let logits_ref = matrix(r.get("logits").unwrap());
    let tokens: Vec<usize> = r
        .get("tokens")
        .and_then(|t| t.as_array())
        .unwrap()
        .iter()
        .map(|t| t.as_i64().unwrap() as usize)
        .collect();
    let w = net(&dir);
    let tol = 2e-4f32; // AudioTest: the CPU tolerance

    let mut s = w.encode(&mel).unwrap();
    // encoder output: the first 50 positions, the first 32 channels (the d of this checkpoint is 32 for all of them)
    let enc = s.encoder_output();
    let d = w.config().d_model;
    let mut enc_err = 0f32;
    for p in 0..50 {
        for i in 0..32 {
            enc_err = enc_err.max((enc[p * d + i] - enc_ref[p][i]).abs());
        }
    }
    assert!(
        enc_err < tol,
        "tiny Whisper encoder output equals transformers: max abs diff {enc_err}"
    );

    let vocab = w.config().vocab;
    let mut logits = vec![0f32; vocab];
    s.decode(&tokens, 0, &mut logits).unwrap();
    let last = &logits_ref[tokens.len() - 1];
    let log_err = logits.iter().zip(last).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(
        log_err < tol,
        "decoder logits after 5 tokens in one call equal transformers: {log_err}"
    );

    let mut step_err = 0f32;
    let mut row = vec![0f32; vocab];
    for i in 0..tokens.len() {
        s.decode(&tokens[i..i + 1], i, &mut row).unwrap();
        for k in 0..vocab {
            step_err = step_err.max((row[k] - logits_ref[i][k]).abs());
        }
    }
    assert!(
        step_err < tol,
        "token-by-token decoding with the KV cache equals transformers: {step_err}"
    );

    let cross = s
        .cross_attention(&[257, 262, 5, 77, 130, 256], &[(1, 0), (1, 1)])
        .unwrap();
    let row_sum: f32 = cross[0][2 * 50..3 * 50].iter().sum();
    assert!(
        cross.len() == 2 && (row_sum - 1.0).abs() < 1e-4,
        "cross-attention rows are probabilities: {row_sum}"
    );
}

#[test]
fn session_of_on_an_external_encoder_output_equals_encode() {
    let Some(f) = tiny_fixture() else { return };
    let w = net(&f.dir);
    let vocab = w.config().vocab;
    let mut orig = w.encode(&f.mel).unwrap();
    let enc = orig.encoder_output().to_vec();
    let want = logits_token_by_token(&mut *orig, &f.tokens, vocab);
    let mut external = w.session_of(&enc, None, None).unwrap();
    let got = logits_token_by_token(&mut *external, &f.tokens, vocab);
    assert_eq!(got, want);
    let err = w.session_of(&enc[..3], None, None).err().expect("wrong encoder output length");
    assert!(err.to_string().contains("encoder output has 3 values"), "{err}");
}

// ------------------------------------------------------------------ malformed checkpoints are errors

/// A copy of the tiny checkpoint directory whose `config.json` is the original with `from` replaced by `to`.
fn with_config(src: &Path, name: &str, from: &str, to: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("jllm-whisper-{name}-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let cfg = fs::read_to_string(src.join("config.json")).unwrap();
    assert!(cfg.contains(from), "config.json has no {from}");
    fs::write(dir.join("config.json"), cfg.replace(from, to)).unwrap();
    fs::copy(src.join("model.safetensors"), dir.join("model.safetensors")).unwrap();
    dir
}

#[test]
fn a_checkpoint_that_does_not_fit_its_config_is_an_error_not_a_panic() {
    let Some(f) = tiny_fixture() else { return };
    // one more encoder layer than the file has: a missing tensor
    let cfg = fs::read_to_string(f.dir.join("config.json")).unwrap();
    let layers = json::parse(&cfg).unwrap().num("encoder_layers", 0);
    let dir = with_config(
        &f.dir,
        "layers",
        &format!("\"encoder_layers\": {layers}"),
        &format!("\"encoder_layers\": {}", layers + 1),
    );
    let e = WhisperWeights::load(&dir).unwrap_err().to_string();
    assert!(e.contains("no tensor") && e.contains("encoder.layers."), "{e}");
    let _ = fs::remove_dir_all(&dir);
    // a different d_model: the first matrix has the wrong number of values
    let dir = with_config(&f.dir, "dmodel", "\"d_model\": 64", "\"d_model\": 32");
    let e = WhisperWeights::load(&dir).unwrap_err().to_string();
    assert!(e.contains("values, expected"), "{e}");
    let _ = fs::remove_dir_all(&dir);
    // no model.safetensors at all
    let dir = std::env::temp_dir().join(format!("jllm-whisper-empty-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("config.json"), fs::read_to_string(f.dir.join("config.json")).unwrap()).unwrap();
    assert!(WhisperWeights::load(&dir).is_err());
    let _ = fs::remove_dir_all(&dir);
}
