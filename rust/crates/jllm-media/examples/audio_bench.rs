//! Port of `AudioBench.java`: speed of the audio models (run under the heavy lock, `scripts/audio-bench.sh`).
//!
//! `audio_bench stt <whisper-dir> <audio-file> [cpu|metal] [decoder auto|on|off] [reps]`
//! `audio_bench tts <OuteTTS-dir> "text" [voice] [reps] [--key=value ...]`
//! `audio_bench codec <WavTokenizer.gguf> [frames] [reps]`
//!
//! `stt` runs on the CPU Whisper (A2/A3) or the Metal Whisper (A6) through `WhisperModel::load`; `tts` runs
//! OuteTTS on the engine and WavTokenizer codec; `codec` times WavTokenizerDecoder alone. Missing model directories
//! or GGUF files produce the Java load/IO error (the shell wrapper skips absent models).
use jllm_base::Settings;
use jllm_engine::loader::ModelLoader;
use jllm_media::audio::{
    AudioDecoder, LogMel, NoHooks, NoSpeechHooks, OuteTts, Options, SpeechModel, SpeechOptions, WavTokenizerDecoder,
    WhisperModel, WhisperNet, WhisperTranscriber,
};
use std::sync::Arc;
use std::time::Instant;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn fail(msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(1);
}

/// `java.util.Random`'s 48-bit LCG, for the codec frames of the `codec` benchmark.
struct JavaRandom {
    seed: u64,
}
impl JavaRandom {
    fn new(seed: i64) -> JavaRandom {
        JavaRandom { seed: (seed as u64) ^ 0x5DEECE66D }
    }
    fn next(&mut self, bits: u32) -> i32 {
        self.seed = (self.seed.wrapping_mul(0x5DEECE66D).wrapping_add(0xB)) & ((1u64 << 48) - 1);
        (self.seed >> (48 - bits)) as i32
    }
    fn next_int_bound(&mut self, bound: i32) -> i32 {
        if bound <= 0 {
            return 0;
        }
        if bound & (bound - 1) == 0 {
            return ((bound as i64 * self.next(31) as i64) >> 31) as i32;
        }
        loop {
            let bits = self.next(31);
            let val = bits % bound;
            if bits.wrapping_sub(val).wrapping_add(bound - 1) >= 0 {
                return val;
            }
        }
    }
}

fn stt(a: &[String]) -> Result<(), String> {
    let dir = std::path::Path::new(a.get(1).ok_or("stt <whisper dir> <audio>")?);
    let audio_file = a.get(2).ok_or("stt <whisper dir> <audio>")?;
    let backend = a.get(3).map(String::as_str).unwrap_or("metal");
    let decoder = a.get(4).map(String::as_str).unwrap_or("auto");
    let reps: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(3);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let t0 = Instant::now();
    let model = WhisperModel::load(dir, backend, threads, 1500, decoder).map_err(|e| e.to_string())?;
    let net: Arc<dyn WhisperNet> = model.net.clone();
    let load_s = t0.elapsed().as_secs_f64();
    let tok = &model.tokenizer;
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
    let tr: WhisperTranscriber<'_> = model.transcriber().map_err(|e| e.to_string())?;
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

fn tts(a: &[String]) -> Result<(), String> {
    let dir = std::path::Path::new(a.get(1).ok_or("tts <OuteTTS dir> <text> [voice] [reps] [settings...]")?);
    let text = a.get(2).ok_or("tts <OuteTTS dir> <text> [voice] [reps] [settings...]")?;
    let voice: Option<&str> = if a.len() > 3 && a[3] != "-" { Some(a[3].as_str()) } else { None };
    let reps: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(3);
    let mut st_args: Vec<String> = vec!["tts".to_string()];
    st_args.extend(a.iter().skip(5).cloned());
    let s = Settings::load(&st_args).map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    let hub = ModelLoader::hub(&s).map_err(|e| e.to_string())?;
    let m = OuteTts::load(&s, &hub, dir).map_err(|e| e.to_string())?;
    println!("{}: load {:.1} s", m.describe(), t0.elapsed().as_secs_f64());
    let mut rt = Vec::new();
    let mut audio = 0f64;
    for i in 0..reps + 1 {
        let st = Instant::now();
        let pcm = m
            .synthesize(text, voice, &SpeechOptions::default(), &mut NoSpeechHooks)
            .map_err(|e| e.to_string())?;
        let sec = st.elapsed().as_secs_f64();
        audio = pcm.len() as f64 / 24000.0;
        if i > 0 {
            rt.push(sec);
        }
    }
    let med = median(rt);
    println!(
        "  {:.2} s of audio in {:.2} s: real-time factor {:.2} (median of {}, first run excluded)",
        audio,
        med,
        med / audio.max(1e-9),
        reps
    );
    Ok(())
}

fn codec(a: &[String]) -> Result<(), String> {
    let path = std::path::Path::new(a.get(1).ok_or("codec <WavTokenizer.gguf> [frames] [reps]")?);
    let frames: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(750);
    let reps: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(3);
    let mut codes = vec![0i32; frames];
    let mut r = JavaRandom::new(1);
    for c in &mut codes {
        *c = r.next_int_bound(4096);
    }
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let d = WavTokenizerDecoder::new(path, threads).map_err(|e| e.to_string())?;
    let mut rt = Vec::new();
    for i in 0..reps + 1 {
        let s = Instant::now();
        let pcm = d.decode(&codes);
        std::hint::black_box(&pcm);
        if i > 0 {
            rt.push(s.elapsed().as_secs_f64());
        }
    }
    let audio = frames as f64 * 320.0 / 24000.0;
    let med = median(rt);
    println!(
        "codec: {} frames = {:.1} s of audio in {:.2} s, real-time factor {:.3}",
        frames,
        audio,
        med,
        med / audio.max(1e-9)
    );
    Ok(())
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.is_empty() {
        fail("usage: audio_bench stt|tts|codec ...");
    }
    let r = match a[0].as_str() {
        "stt" => stt(&a),
        "tts" => tts(&a),
        "codec" => codec(&a),
        other => Err(format!("stt | tts | codec (got {other})")),
    };
    if let Err(e) = r {
        eprintln!("audio_bench: {e}");
        std::process::exit(1);
    }
}
