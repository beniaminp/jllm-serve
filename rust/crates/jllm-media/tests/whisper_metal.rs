//! Whisper on Metal (work package A6) through `jllm-metal`'s emulator (or the real GPU when the emulator library is
//! absent): the `WhisperMetal` assertions of `src/test/java/org/robomiri/jllm/AudioTest.java` (`tinyWhisper`, all
//! three backends: half weights, `exact`, and the GPU decoder), and the CPU = Metal within-tolerance checks on the
//! committed `fixtures/media/whisper-tiny` checkpoint.
//!
//! Tests skip with a message when the emulator library (`scripts/build-metal-emu.sh`) and a Metal GPU are both absent.

use std::fs;
use std::path::{Path, PathBuf};

use jllm_base::Value;
use jllm_base::json;
use jllm_metal::{OpenOptions, emu_lock};
use jllm_media::audio::metal_loader;
use jllm_media::audio::{
    NoHooks, Options, WhisperCpu, WhisperNet, WhisperSession, WhisperTranscriber, WhisperWeights,
};
use jllm_tokenizer::tokenizer::Tokenizer;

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

/// The emulator when its library is there (preferred: deterministic on any host), else the real GPU; `None` when
/// neither is available.
fn open_opts() -> Option<(OpenOptions, bool)> {
    let emu = OpenOptions { emulator: Some(true), lib: None };
    if jllm_metal::metal::available(&emu) {
        return Some((emu, true));
    }
    let gpu = OpenOptions { emulator: Some(false), lib: None };
    if jllm_metal::metal::available(&gpu) {
        return Some((gpu, false));
    }
    None
}

fn max_abs(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len(), "length");
    got.iter()
        .zip(want)
        .fold(0f64, |m, (&a, &b)| m.max((a as f64 - b as f64).abs()))
}

/// Runs the token-by-token cached decode through `s`, returning `[n][vocab]`.
fn logits_token_by_token(s: &mut dyn WhisperSession, tokens: &[usize], vocab: usize) -> Vec<f32> {
    let mut all = vec![0f32; tokens.len() * vocab];
    let mut row = vec![0f32; vocab];
    for i in 0..tokens.len() {
        s.decode(&tokens[i..i + 1], i, &mut row).unwrap();
        all[i * vocab..(i + 1) * vocab].copy_from_slice(&row);
    }
    all
}

#[test]
fn audiotest_tiny_whisper_metal_checks() {
    let dir = repo_audio("tiny-whisper");
    let ref_path = repo_audio("tiny-whisper-ref.json");
    if !dir.join("model.safetensors").is_file() || !ref_path.is_file() {
        eprintln!("skipped: src/test/resources/audio/tiny-whisper is not in this checkout");
        return;
    }
    let Some((opts, emu)) = open_opts() else {
        eprintln!(
            "SKIP: no Metal GPU and libjllm_metal_emu not found (run scripts/build-metal-emu.sh)"
        );
        return;
    };
    let _lock = emu_lock();
    let _ = emu;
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

    // AudioTest.tinyWhisper: cpu 2e-4, metal-exact 2e-3, metal (half tiles) 1.5e-2 absolute.
    let backends = [
        ("metal", false, "off", 1.5e-2f64),
        ("metal-exact", true, "off", 2e-3f64),
        ("metal-gpu-decoder", false, "on", 1.5e-2f64),
    ];
    for (name, exact, decoder, tol) in backends {
        let w = WhisperWeights::load(&dir).expect("load tiny-whisper");
        let vocab = w.cfg.vocab;
        let net = metal_loader::try_create_with(w, 4, decoder, exact, &opts)
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .unwrap_or_else(|| panic!("{name}: Metal unavailable"));
        assert!(net.name().starts_with("metal ("), "{}", net.name());
        let mut s = net.encode(&mel).unwrap_or_else(|e| panic!("{name} encode: {e}"));
        let enc = s.encoder_output();
        let d = net.config().d_model;
        let mut enc_err = 0f64;
        for p in 0..50 {
            for i in 0..32 {
                enc_err = enc_err.max((enc[p * d + i] as f64 - enc_ref[p][i] as f64).abs());
            }
        }
        assert!(
            enc_err < tol,
            "{name}: tiny Whisper encoder output equals transformers: max abs diff {enc_err}"
        );

        let mut logits = vec![0f32; vocab];
        s.decode(&tokens, 0, &mut logits).unwrap();
        let last = &logits_ref[tokens.len() - 1];
        let log_err = max_abs(&logits, last);
        assert!(
            log_err < tol,
            "{name}: decoder logits after {} tokens in one call equal transformers: {log_err}",
            tokens.len()
        );

        let mut step_err = 0f64;
        let mut row = vec![0f32; vocab];
        for i in 0..tokens.len() {
            s.decode(&tokens[i..i + 1], i, &mut row).unwrap();
            step_err = step_err.max(max_abs(&row, &logits_ref[i]));
        }
        assert!(
            step_err < tol,
            "{name}: token-by-token decoding with the KV cache equals transformers: {step_err}"
        );

        let cross = s
            .cross_attention(&[257, 262, 5, 77, 130, 256], &[(1, 0), (1, 1)])
            .unwrap();
        let row_sum: f32 = cross[0][2 * 50..3 * 50].iter().sum();
        assert!(
            cross.len() == 2 && (row_sum - 1.0).abs() < 1e-4,
            "{name}: cross-attention rows are probabilities: {row_sum}"
        );
    }
}

/// AudioTest `signal(n)`: a 440 Hz tone, a chirp and a 3100 Hz tone, as f32.
fn audiotest_signal(n: usize) -> Vec<f32> {
    use std::f64::consts::PI;
    (0..n)
        .map(|i| {
            let t = i as f64 / 16000.0;
            (0.3 * (2.0 * PI * 440.0 * t).sin() + 0.2 * (2.0 * PI * (300.0 + 1500.0 * t) * t).sin()
                + 0.05 * (2.0 * PI * 3100.0 * t).sin()) as f32
        })
        .collect()
}

#[test]
fn audiotest_tiny_whisper_metal_transcriber_checks() {
    let dir = repo_audio("tiny-whisper");
    if !dir.join("model.safetensors").is_file() || !dir.join("tokenizer.json").is_file() {
        eprintln!("skipped: src/test/resources/audio/tiny-whisper is not in this checkout");
        return;
    }
    let Some((opts, _emu)) = open_opts() else {
        eprintln!("SKIP: no Metal GPU and libjllm_metal_emu not found (run scripts/build-metal-emu.sh)");
        return;
    };
    let _lock = emu_lock();
    let tok = Tokenizer::load(&dir.join("tokenizer.json")).expect("tokenizer");
    let audio = audiotest_signal(16000);
    let o = Options {
        fallback: false,
        condition_on_previous: false,
        word_timestamps: true,
        ..Options::default()
    };
    for (name, exact, decoder) in [
        ("metal", false, "off"),
        ("metal-exact", true, "off"),
        ("metal-gpu-decoder", false, "on"),
    ] {
        let w = WhisperWeights::load(&dir).expect("load tiny-whisper");
        let net = metal_loader::try_create_with(w, 4, decoder, exact, &opts)
            .unwrap()
            .expect("Metal net");
        let tr = WhisperTranscriber::new(&net, &tok, Some(&dir)).expect("transcriber");
        let a = tr.transcribe(&audio, &o, &mut NoHooks).unwrap();
        let b = tr.transcribe(&audio, &o, &mut NoHooks).unwrap();
        assert!(
            a.text == b.text && a.segments.len() == b.segments.len(),
            "{name}: greedy decoding is deterministic ({} segments, {} chars)",
            a.segments.len(),
            a.text.len()
        );
        let mut ordered = true;
        for sg in &a.segments {
            ordered &= sg.start >= 0.0 && sg.end >= sg.start && sg.end <= a.duration + 1.0;
            for w in &sg.words {
                ordered &= w.end >= w.start;
            }
        }
        assert!(ordered, "{name}: segment and word times are ordered");
        let no_ts = Options {
            timestamps: false,
            fallback: false,
            condition_on_previous: false,
            ..Options::default()
        };
        let n = tr.transcribe(&audio, &no_ts, &mut NoHooks).unwrap();
        assert!(
            n.segments.len() <= 1 && n.duration > 0.99,
            "{name}: a window decoded without timestamps is one segment"
        );
        let empty = tr.transcribe(&[], &Options::default(), &mut NoHooks).unwrap();
        assert!(
            empty.segments.is_empty() && empty.text.is_empty(),
            "{name}: no audio, no segments"
        );
        let longer = tr
            .transcribe(&audiotest_signal(16000 * 3), &o, &mut NoHooks)
            .unwrap();
        assert!(
            longer.duration > 2.9,
            "{name}: audio longer than the window is read in several windows ({} segments)",
            longer.segments.len()
        );
    }
}

/// The stage timing loop of `AudioBench.stt` (load, encoder + cross-attention keys/values, one decoder step),
/// ported to the tiny fixture. Ignored by default because it only prints times and is slow on the emulator.
#[test]
#[ignore = "AudioBench-style timing only; run with --ignored --nocapture"]
fn audio_bench_whisper_metal_stages() {
    use std::time::Instant;
    let dir = fixture("media/whisper-tiny");
    let Some((opts, _emu)) = open_opts() else {
        eprintln!("SKIP: no Metal GPU and libjllm_metal_emu not found");
        return;
    };
    let _lock = emu_lock();
    let flat = read_f32(&dir.join("mel.f32"));
    let frames = flat.len() / 80;
    let mel: Vec<Vec<f32>> = (0..80).map(|m| flat[m * frames..(m + 1) * frames].to_vec()).collect();
    let manifest = json::parse(&fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    let prompt = manifest
        .get("tokens")
        .and_then(|t| t.as_array())
        .and_then(|t| t.first())
        .and_then(|v| v.as_i64())
        .unwrap_or(50) as usize;
    let t0 = Instant::now();
    let w = WhisperWeights::load(&dir).unwrap();
    let net = metal_loader::try_create_with(w, 4, "off", false, &opts).unwrap().expect("Metal net");
    let load_s = t0.elapsed().as_secs_f64();
    println!("{} on {}: load {load_s:.3} s", dir.display(), net.name());
    let mut enc_ms = Vec::new();
    let mut dec_ms = Vec::new();
    let vocab = net.config().vocab;
    for _ in 0..2 {
        let t = Instant::now();
        let mut s = net.encode(&mel).unwrap();
        enc_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        let mut logits = vec![0f32; vocab];
        s.decode(&[prompt], 0, &mut logits).unwrap();
        let t = Instant::now();
        for k in 0..4 {
            s.decode(&[prompt], 1 + k, &mut logits).unwrap();
        }
        dec_ms.push(t.elapsed().as_secs_f64() * 1000.0 / 4.0);
    }
    println!(
        "  encoder + cross-attention {:.1} ms, decoder step {:.1} ms",
        enc_ms[1], dec_ms[1]
    );
}

#[test]
fn cpu_equals_metal_within_tolerance() {
    let dir = fixture("media/whisper-tiny");
    if !dir.join("model.safetensors").is_file() {
        eprintln!("skipped: {} is missing", dir.display());
        return;
    }
    let Some((opts, _emu)) = open_opts() else {
        eprintln!("SKIP: no Metal GPU and libjllm_metal_emu not found (run scripts/build-metal-emu.sh)");
        return;
    };
    let _lock = emu_lock();

    let flat = read_f32(&dir.join("mel.f32"));
    let frames = flat.len() / 80;
    let mel: Vec<Vec<f32>> = (0..80).map(|m| flat[m * frames..(m + 1) * frames].to_vec()).collect();
    let manifest = json::parse(&fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    let tokens: Vec<usize> = manifest
        .get("tokens")
        .and_then(|t| t.as_array())
        .expect("tokens")
        .iter()
        .map(|t| t.as_i64().expect("token") as usize)
        .collect();

    let cpu = WhisperCpu::new(WhisperWeights::load(&dir).unwrap(), 4);
    let vocab = cpu.config().vocab;
    let mut cs = cpu.encode(&mel).unwrap();
    let cpu_enc = cs.encoder_output().to_vec();
    let cpu_logits = logits_token_by_token(&mut *cs, &tokens, vocab);

    // The Java chapter (21.6) reports the exact mode agreeing with the CPU to 2e-3 and half tiles to 2.5e-3 on this
    // tiny checkpoint; the GPU decoder's half-rounded weights accumulate a little more over the layers, so its logits
    // tolerance is 5e-3 (measured below: exact 1.4e-6 / 2.5e-6, half encoder 8.6e-4, CPU decoder logits 1.2e-3,
    // GPU decoder logits 2.8e-3).
    for (name, exact, decoder, enc_tol, log_tol) in [
        ("metal-exact", true, "off", 2e-3f64, 2e-3f64),
        ("metal-exact-gpu-decoder", true, "on", 2e-3f64, 2e-3f64),
        ("metal", false, "off", 2.5e-3f64, 2.5e-3f64),
        ("metal-gpu-decoder", false, "on", 2.5e-3f64, 5e-3f64),
    ] {
        let w = WhisperWeights::load(&dir).unwrap();
        let net = metal_loader::try_create_with(w, 4, decoder, exact, &opts)
            .unwrap()
            .expect("Metal net");
        let mut s = net.encode(&mel).unwrap();
        let enc_err = max_abs(s.encoder_output(), &cpu_enc);
        assert!(
            enc_err < enc_tol,
            "{name}: encoder vs CPU max abs diff {enc_err} >= {enc_tol}"
        );
        let got = logits_token_by_token(&mut *s, &tokens, vocab);
        let log_err = max_abs(&got, &cpu_logits);
        assert!(
            log_err < log_tol,
            "{name}: logits vs CPU max abs diff {log_err} >= {log_tol}"
        );
        // The one-call prefix and the two-call prefix (positions 0..3 then 3..6) end at the same last row.
        let mut s2 = net.encode(&mel).unwrap();
        let mut last = vec![0f32; vocab];
        s2.decode(&tokens, 0, &mut last).unwrap();
        assert!(
            max_abs(&last, &cpu_logits[(tokens.len() - 1) * vocab..]) < log_tol,
            "{name}: one call, last row"
        );
        let mut row = vec![0f32; vocab];
        s2.decode(&tokens[..3], 0, &mut row).unwrap();
        s2.decode(&tokens[3..], 3, &mut row).unwrap();
        assert!(max_abs(&row, &cpu_logits[(tokens.len() - 1) * vocab..]) < log_tol, "{name}: two calls");
    }
}
