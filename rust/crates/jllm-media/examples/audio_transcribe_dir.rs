//! Port of `AudioTranscribeDir.java`: transcribes every `*.wav` of a directory with one loaded Whisper model (greedy,
//! language given) and writes `{"clip": "text", ...}` as JSON, for `scripts/audio-accuracy.py`:
//!
//! ```text
//! audio_transcribe_dir <whisper dir> <clips dir> <out.json> [cpu|metal|auto] [en]
//! ```

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use jllm_base::{Result, Value, json};
use jllm_media::audio::{AudioDecoder, NoHooks, Options, WhisperModel};

fn usage() -> ! {
    eprintln!("usage: audio_transcribe_dir <whisper dir> <clips dir> <out.json> [cpu|metal|auto] [en]");
    std::process::exit(1);
}

fn run(args: &[String]) -> Result<()> {
    let model_dir = PathBuf::from(&args[0]);
    let clips_dir = PathBuf::from(&args[1]);
    let out_path = PathBuf::from(&args[2]);
    let backend = args.get(3).map(String::as_str).unwrap_or("auto");
    let language: Option<&str> = args.get(4).map(String::as_str).filter(|s| !s.is_empty());
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let model = WhisperModel::load(&model_dir, backend, threads, 1500, "auto")?;
    let dec = AudioDecoder::new("auto", 7200.0);
    let mut files: Vec<PathBuf> = Vec::new();
    for entry in std::fs::read_dir(&clips_dir)? {
        let p = entry?.path();
        if p.extension().is_some_and(|e| e == "wav") {
            files.push(p);
        }
    }
    files.sort();
    let mut out: BTreeMap<String, Value> = BTreeMap::new();
    let mut audio = 0f64;
    let t0 = Instant::now();
    for f in &files {
        let pcm = dec.decode16k(&std::fs::read(f)?)?;
        audio += pcm.len() as f64 / 16000.0;
        let tr = model.transcriber()?;
        let o = Options::default().with_language(language);
        let t = tr.transcribe(&pcm, &o, &mut NoHooks)?;
        let name = f
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
            .trim_end_matches(".wav")
            .to_string();
        out.insert(name, Value::Str(t.text));
    }
    let sec = t0.elapsed().as_secs_f64();
    eprintln!(
        "{} clips, {:.0} s of audio in {:.1} s on {} (real-time factor {:.3})",
        files.len(),
        audio,
        sec,
        model.backend_name(),
        sec / audio.max(1e-9)
    );
    let obj: Vec<(String, Value)> = out.into_iter().collect();
    let v = Value::Object(obj.into_iter().collect());
    std::fs::write(&out_path, json::write(&v))?;
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        usage();
    }
    if let Err(e) = run(&args) {
        eprintln!("audio_transcribe_dir: {e}");
        std::process::exit(1);
    }
}
