//! Port of `AudioBench.java`: speed of the audio models (run under the heavy lock, `scripts/audio-bench.sh`).
//!
//! `audio_bench stt <whisper-dir> <audio-file> [cpu|metal] [decoder auto|on|off] [reps]`
//! `audio_bench tts <OuteTTS-dir> "text" [voice] [reps] [--key=value ...]`
//! `audio_bench codec <WavTokenizer.gguf> [frames] [reps]`
//!
//! `stt` runs on the CPU Whisper (A2/A3). The Metal Whisper (WP A6) and OuteTTS / WavTokenizerDecoder (WP A4) are not
//! in this tree yet and return `Unsupported(... WP ...)`.
use jllm_media::audio::{
    AudioDecoder, LogMel, NoHooks, Options, WhisperCpu, WhisperNet, WhisperTranscriber, WhisperWeights,
};
use jllm_tokenizer::Tokenizer;
use std::time::Instant;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn fail(msg: &str) -> ! {
    eprintln!("Unsupported: {msg}");
    std::process::exit(1);
}

fn stt(a: &[String]) -> Result<(), String> {
    let dir = std::path::Path::new(a.get(1).ok_or("stt <whisper dir> <audio>")?);
    let audio_file = a.get(2).ok_or("stt <whisper dir> <audio>")?;
    let backend = a.get(3).map(String::as_str).unwrap_or("metal");
    let _decoder = a.get(4).map(String::as_str).unwrap_or("auto");
    let reps: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(3);
    if backend == "metal" {
        fail("Whisper on Metal (A6) — WP A6");
    }
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let t0 = Instant::now();
    let weights = WhisperWeights::load(dir).map_err(|e| e.to_string())?;
    let net = WhisperCpu::new(weights, threads);
    let load_s = t0.elapsed().as_secs_f64();
    let tok = Tokenizer::load(&dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
    let bytes = std::fs::read(audio_file).map_err(|e| format!("{audio_file}: {e}"))?;
    let audio = AudioDecoder::new("auto", 7200.0).decode16k(&bytes).map_err(|e| e.to_string())?;
    let seconds = audio.len() as f64 / 16000.0;
    println!(
        "{} on {}: load {:.1} s, {:.1} s of audio",
        dir.file_name().map(|n| n.to_string_lossy()).unwrap_or_default(),
        net.name(),
        load_s,
        seconds
    );
    let cfg = net.config().clone();
    let frames = cfg.window_frames();
    let mel = LogMel::new(cfg.n_mels);
    let win = audio.len().min(frames * 160);
    let w = audio[..win].to_vec();
    let mut tm = Vec::new();
    let mut te = Vec::new();
    let mut td = Vec::new();
    for _ in 0..reps + 1 {
        let s = Instant::now();
        let feat = mel.compute(&w, frames * 160 - win);
        let e = s.elapsed().as_secs_f64() * 1e3;
        tm.push(e);
        let mut window: Vec<Vec<f32>> = vec![Vec::with_capacity(frames); feat.len()];
        for (k, row) in feat.iter().enumerate() {
            let n = frames.min(row.len());
            window[k].extend_from_slice(&row[..n]);
            if n < frames {
                window[k].resize(frames, 0.0);
            }
        }
        let s2 = Instant::now();
        let mut ses = net.encode(&window).map_err(|e| e.to_string())?;
        te.push(s2.elapsed().as_secs_f64() * 1e3);
        let mut logits = vec![0f32; cfg.vocab];
        let sot = tok.token_id("<|startoftranscript|>");
        let prompt = [sot.max(0) as usize];
        ses.decode(&prompt, 0, &mut logits).map_err(|e| e.to_string())?;
        let s3 = Instant::now();
        let n = 20;
        for k in 0..n {
            ses.decode(&prompt, 1 + k, &mut logits).map_err(|e| e.to_string())?;
        }
        td.push(s3.elapsed().as_secs_f64() * 1e3 / n as f64);
    }
    println!(
        "  log-mel {:.0} ms, encoder + cross-attention keys/values {:.0} ms, decoder step {:.1} ms (medians of {})",
        median(tm[1..].to_vec()),
        median(te[1..].to_vec()),
        median(td[1..].to_vec()),
        reps
    );
    let tr = WhisperTranscriber::new(&net, &tok, Some(dir)).map_err(|e| e.to_string())?;
    let mut rt = Vec::new();
    let mut t = None;
    for _ in 0..reps + 1 {
        let s = Instant::now();
        let res = tr.transcribe(&audio, &Options::default(), &mut NoHooks).map_err(|e| e.to_string())?;
        rt.push(s.elapsed().as_secs_f64());
        t = Some(res);
    }
    let med = median(rt[1..].to_vec());
    let t = t.expect("transcript");
    let tokens: usize = t.segments.iter().map(|x| x.tokens.len()).sum();
    let shown = if t.text.chars().count() > 100 {
        format!("{}...", t.text.chars().take(100).collect::<String>())
    } else {
        t.text.clone()
    };
    println!(
        "  transcription: {:.2} s for {:.1} s of audio, real-time factor {:.3} ({} segments, {} tokens)",
        med,
        seconds,
        med / seconds,
        t.segments.len(),
        tokens
    );
    println!("  \"{shown}\"");
    Ok(())
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.is_empty() {
        fail("usage: audio_bench stt|tts|codec ...");
    }
    match a[0].as_str() {
        "stt" => {
            if let Err(e) = stt(&a) {
                eprintln!("audio_bench: {e}");
                std::process::exit(1);
            }
        }
        "tts" => fail("OuteTTS text-to-speech (OuteTTS, WavTokenizerDecoder) — WP A4"),
        "codec" => fail("WavTokenizerDecoder — WP A4"),
        other => fail(&format!("stt | tts | codec (got {other})")),
    }
}
