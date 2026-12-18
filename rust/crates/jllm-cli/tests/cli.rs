//! End-to-end checks of the `jllm` binary: help and exit codes, the `config` command against the Java golden
//! `describe()` output, the media usage / not-ported boundaries, and the text commands on the committed tiny Qwen2
//! fixture (`fixtures/cli/tiny-qwen2`, 633 KB, converted to the Q4_0 cache in a temporary model directory).
//!
//! The audio transcription check uses `src/test/resources/audio/tiny-whisper` when present and skips with a message
//! otherwise; speak needs the WavTokenizer GGUF from the cache and is not exercised without it.

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

const USAGE: &str = r#"usage: jllm <command> [options]
  download   fetch the model from the Hugging Face Hub
  chat       interactive chat in the terminal
  run        single prompt completion (--prompt "...")
  serve      OpenAI-compatible HTTP server (--image-model <repo> adds /v1/images; --model none: images only)
  image      generate a picture with a Stable Diffusion model (--image-model <repo|folder> --prompt "...")
  video      generate a clip with AnimateDiff (--video-model <motion adapter repo|folder> --prompt "..." --frames 16 --fps 8 --out clip.mp4)
  transcribe speech to text with a Whisper model (--model <repo> --audio <file> [--language de] [--translate true] [--format text|json|srt|vtt|verbose_json] [--words true])
  speak      text to speech with an OuteTTS model (--model <repo> --prompt "..." [--voice <name>] [--speed 1.0] --out speech.wav)
  bench      measure prefill/decode throughput
  config     print the effective configuration and where each value comes from
options (defaults in src/main/resources/jllm.properties; override with --config <file> or flags):
  --model <repo|file.gguf>  --revision <rev>  --dir <path>  --quant q4|q8|q2k|q6k  --head-quant q8|q6k  --low-disk
  --gguf-file <name>    --gguf-quant <label> (a GGUF repo: pick the file; the file is used as it is)
  --backend cpu|metal   --ctx <n>            --batch <n>         --threads <n>
  --temp <t> --top-k <k> --top-p <p> --min-p <p> --rep-penalty <r> --seed <s> --max-tokens <n>
  --think               --system "..."       --host <h>          --port <p>
  --prompt "..."        --raw (run: no chat template)
  any property key directly, e.g. --server.port 9000 or --bench.rounds=5"#;

fn manifest() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        static N: AtomicU32 = AtomicU32::new(0);
        let p = std::env::temp_dir().join(format!(
            "jllm-cli-test-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run(cwd: &Path, args: &[&str], stdin: Option<&str>) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_jllm"));
    cmd.current_dir(cwd).args(args).env_remove("JLLM_CONFIG");
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    if stdin.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    let mut child = cmd.spawn().expect("spawn jllm");
    if let Some(input) = stdin {
        child.stdin.take().unwrap().write_all(input.as_bytes()).unwrap();
    }
    child.wait_with_output().expect("wait jllm")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// A copy of the committed tiny Qwen2 model, so the cache the loader writes stays out of the fixture directory.
fn tiny_model() -> TempDir {
    let dir = TempDir::new("models");
    let model = dir.path().join("tiny-qwen2");
    fs::create_dir_all(&model).unwrap();
    let src = manifest().join("../../fixtures/cli/tiny-qwen2");
    for f in ["config.json", "model.safetensors", "tokenizer.json"] {
        fs::copy(src.join(f), model.join(f)).unwrap_or_else(|e| panic!("copy {f}: {e}"));
    }
    dir
}

fn common_model_args(dir: &Path) -> Vec<String> {
    vec![
        "--dir".to_string(),
        dir.to_string_lossy().into_owned(),
        "--model".to_string(),
        "tiny-qwen2".to_string(),
        "--backend".to_string(),
        "cpu".to_string(),
        "--batch".to_string(),
        "16".to_string(),
        "--temp".to_string(),
        "0".to_string(),
    ]
}

fn as_refs(args: &[String]) -> Vec<&str> {
    args.iter().map(String::as_str).collect()
}

#[test]
fn help_unknown_command_and_exit_codes() {
    let cwd = TempDir::new("cwd");
    for args in [vec![], vec!["-h"], vec!["--help"]] {
        let out = run(cwd.path(), &args, None);
        assert_eq!(out.status.code(), Some(0), "exit code for {args:?}");
        assert!(out.stdout.is_empty(), "usage goes to stderr");
        assert_eq!(text(&out.stderr), format!("{USAGE}\n"));
    }
    let out = run(cwd.path(), &["bogus"], None);
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(text(&out.stderr), format!("unknown command: bogus\n{USAGE}\n"));
}

#[test]
fn config_prints_defaults_and_sources_like_java() {
    let cwd = TempDir::new("cwd");
    let out = run(cwd.path(), &["config"], None);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    assert!(out.stderr.is_empty());
    let golden = fs::read_to_string(manifest().join("../../fixtures/settings/defaults.txt")).unwrap();
    assert_eq!(text(&out.stdout), golden, "the bundled defaults and describe() format are Java's");

    let out = run(cwd.path(), &["config", "--ctx", "1024", "--server.port=9000"], None);
    assert_eq!(out.status.code(), Some(0));
    let s = text(&out.stdout);
    assert!(s.contains("backend.ctx                    = 1024"), "{s}");
    assert!(s.contains("(command line)"), "{s}");
    assert!(s.contains("server.port                    = 9000"), "{s}");
}

#[test]
fn settings_errors_match_java_messages_and_exit_2() {
    let cwd = TempDir::new("cwd");
    let cases: &[(&[&str], &str)] = &[
        (
            &["run", "--nope", "1"],
            "unknown option --nope (see jllm.properties for valid keys)",
        ),
        (
            &["run", "--think", "flase"],
            "unexpected argument 'flase' (options are --key value or --key=value; boolean flags take true/false or stand alone)",
        ),
        (&["run", "--ctx", "lots"], "backend.ctx must be an integer, got 'lots'"),
        (&["run", "--prompt", "hi", "--bogus"], "unknown option --bogus (see jllm.properties for valid keys)"),
    ];
    for (args, want) in cases {
        let out = run(cwd.path(), args, None);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {}", text(&out.stderr));
        assert_eq!(text(&out.stderr).trim_end(), *want, "{args:?}");
    }
    let missing = cwd.path().join("missing.properties");
    let out = run(cwd.path(), &["config", "--config", missing.to_str().unwrap()], None);
    assert_eq!(out.status.code(), Some(1));
    assert!(
        text(&out.stderr).contains(&missing.display().to_string()),
        "{}",
        text(&out.stderr)
    );
}

#[test]
fn download_and_media_boundaries() {
    let cwd = TempDir::new("cwd");
    let missing = cwd.path().join("none.gguf");
    let out = run(cwd.path(), &["download", "--model", missing.to_str().unwrap()], None);
    assert_eq!(out.status.code(), Some(2));
    assert!(
        text(&out.stderr).contains(&format!("no such GGUF file: {}", missing.display())),
        "{}",
        text(&out.stderr)
    );

    // Media resolvers are wired (D4/D6): a local directory that is not a diffusers/motion-adapter folder fails with the
    // Java resolver message, without a Hub request; the commands reach these loaders instead of a WP boundary.
    let not_image = cwd.path().join("not-an-image-model");
    fs::create_dir_all(&not_image).unwrap();
    let not_image_s = not_image.to_str().unwrap().to_string();
    let out = run(cwd.path(), &["download", "--image-model", &not_image_s], None);
    assert_eq!(out.status.code(), Some(1), "{}", text(&out.stderr));
    assert!(text(&out.stderr).contains("is not a complete diffusers folder"), "{}", text(&out.stderr));

    let out = run(cwd.path(), &["download", "--video-model", &not_image_s], None);
    assert_eq!(out.status.code(), Some(1), "{}", text(&out.stderr));
    assert!(text(&out.stderr).contains("is not a motion adapter folder"), "{}", text(&out.stderr));

    let out = run(cwd.path(), &["image"], None);
    assert_eq!(out.status.code(), Some(2));
    assert!(text(&out.stderr).starts_with("usage: jllm image"));

    let out = run(cwd.path(), &["image", "--image-model", &not_image_s, "--prompt", "hi"], None);
    assert_eq!(out.status.code(), Some(1), "{}", text(&out.stderr));
    assert!(text(&out.stderr).contains("is not a complete diffusers folder"), "{}", text(&out.stderr));

    let out = run(cwd.path(), &["video"], None);
    assert_eq!(out.status.code(), Some(2));
    assert!(text(&out.stderr).starts_with("usage: jllm video"));

    let out = run(cwd.path(), &["video", "--video-model", "x", "--video.enabled", "false"], None);
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(text(&out.stderr).trim_end(), "video generation is switched off (video.enabled=false)");

    let out = run(cwd.path(), &["video", "--video-model", &not_image_s, "--prompt", "hi"], None);
    assert_eq!(out.status.code(), Some(1), "{}", text(&out.stderr));
    assert!(text(&out.stderr).contains("is not a motion adapter folder"), "{}", text(&out.stderr));

    let out = run(cwd.path(), &["serve", "--model", "none", "--port", "0"], None);
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(text(&out.stderr).trim_end(), "--model none needs --image.model or --video.model");
}

#[test]
fn image_and_video_commands_run_on_the_tiny_diffusion_fixtures() {
    let cwd = TempDir::new("media");
    let sd = manifest().join("../../fixtures/media/diffusion/repo/tiny-sd");
    let adapter = manifest().join("../../fixtures/media/diffusion/repo/tiny-motion-adapter");
    // download of a local image model resolves and prints the folder without the Hub
    if sd.join("model_index.json").is_file() {
        let sd_s = sd.to_str().unwrap();
        let out = run(cwd.path(), &["download", "--image-model", sd_s], None);
        assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
        assert_eq!(text(&out.stdout).trim(), sd_s);
    }
    if !sd.join("unet/diffusion_pytorch_model.safetensors").is_file() {
        eprintln!("SKIPPED: tiny-sd diffusers fixture is absent at {}", sd.display());
        return;
    }
    let sd_s = sd.to_str().unwrap().to_string();
    let out_png = cwd.path().join("picture.png");
    let out_png_s = out_png.to_str().unwrap().to_string();
    let args: Vec<&str> = vec![
        "image",
        "--image-model",
        &sd_s,
        "--prompt",
        "a cat",
        "--backend",
        "cpu",
        "--image.backend",
        "cpu",
        "--image.precision",
        "f32",
        "--image.vae-tile",
        "64",
        "--image.vae-tile-overlap",
        "8",
        "--steps",
        "1",
        "--guidance",
        "0",
        "--seed",
        "7",
        "--scheduler",
        "euler",
        "--width",
        "64",
        "--height",
        "64",
        "--out",
        &out_png_s,
    ];
    let out = run(cwd.path(), &args, None);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    let img = jllm_media::diffusion::imaging::decode(&fs::read(&out_png).unwrap()).unwrap();
    assert_eq!((img.width, img.height), (64, 64));

    if !adapter.join("diffusion_pytorch_model.safetensors").is_file() {
        eprintln!("SKIPPED: tiny-motion-adapter fixture is absent at {}", adapter.display());
        return;
    }
    let adapter_s = adapter.to_str().unwrap().to_string();
    let out_gif = cwd.path().join("clip.gif");
    let out_gif_s = out_gif.to_str().unwrap().to_string();
    let args: Vec<&str> = vec![
        "video",
        "--video-model",
        &adapter_s,
        "--base-model",
        &sd_s,
        "--prompt",
        "a cat",
        "--backend",
        "cpu",
        "--video.backend",
        "cpu",
        "--video.precision",
        "f32",
        "--video.ffmpeg",
        "off",
        "--frames",
        "1",
        "--fps",
        "8",
        "--steps",
        "1",
        "--guidance",
        "0",
        "--seed",
        "7",
        "--scheduler",
        "ddim",
        "--width",
        "64",
        "--height",
        "64",
        "--image.vae-tile",
        "64",
        "--image.vae-tile-overlap",
        "8",
        "--out",
        &out_gif_s,
    ];
    let out = run(cwd.path(), &args, None);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    let gif = fs::read(&out_gif).unwrap();
    assert_eq!(&gif[..6], b"GIF89a");
}

#[test]
fn audio_command_arguments_before_loading() {
    let cwd = TempDir::new("cwd");
    let out = run(cwd.path(), &["speak", "--model", "someone/tts"], None);
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(text(&out.stderr).trim_end(), "speak needs --prompt \"text\"");

    let out = run(cwd.path(), &["speak", "--model", "someone/tts", "--prompt", "hi", "--speed", "abc"], None);
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(text(&out.stderr).trim_end(), "For input string: \"abc\"");

    let out = run(cwd.path(), &["transcribe", "--model", "someone/stt"], None);
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(text(&out.stderr).trim_end(), "transcribe needs --audio <file>");
}

#[test]
fn run_chat_and_bench_on_the_tiny_model() {
    let model = tiny_model();
    let cwd = TempDir::new("cwd");

    // run --raw: byte-level tiny tokenizer has no merges, so the output is whatever argmax picks; the prompt is "hi"
    // (2 byte tokens without BOS because the tiny model sets bos_token_id 0 and tokenizer.json has no post-processor).
    let mut args = vec!["run".to_string()];
    args.extend(common_model_args(model.path()));
    args.extend([
        "--ctx".into(),
        "128".into(),
        "--max-tokens".into(),
        "3".into(),
        "--prompt".into(),
        "hi".into(),
        "--raw".into(),
    ]);
    let out = run(cwd.path(), &as_refs(&args), None);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    assert!(!out.stdout.is_empty(), "streamed completion text on stdout");
    let err = text(&out.stderr);
    assert!(err.contains("Model: Qwen2ForCausalLM dim=64 ffn=96 layers=4"), "{err}");
    assert!(err.contains("Backend: cpu"), "{err}");
    assert!(err.contains("2 prompt tok (0 cached)"), "{err}");
    assert!(err.contains("3 generated in "), "{err}");
    assert!(err.contains("finish=length"), "{err}");
    assert!(model.path().join("tiny-qwen2/jllm-q4_0.bin").is_file(), "the converted cache was written");

    // chat: prompt, one reply, /clear, /quit
    let mut args = vec!["chat".to_string()];
    args.extend(common_model_args(model.path()));
    args.extend(["--ctx".into(), "256".into(), "--max-tokens".into(), "2".into()]);
    let out = run(cwd.path(), &as_refs(&args), Some("hi\n/clear\n/quit\n"));
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    let err = text(&out.stderr);
    assert!(err.contains("Type a message, /clear to reset, /quit to exit."), "{err}");
    assert!(err.contains("prompt tok (0 cached)"), "{err}");
    assert!(text(&out.stdout).contains("> "), "the prompt marker is on stdout");

    // bench: 2 tokens, 1 round after warm-up
    let mut args = vec!["bench".to_string()];
    args.extend(common_model_args(model.path()));
    args.extend([
        "--ctx".into(),
        "256".into(),
        "--bench.max-tokens".into(),
        "2".into(),
        "--bench.rounds".into(),
        "1".into(),
        "--bench.prompt-repeat".into(),
        "1".into(),
    ]);
    let out = run(cwd.path(), &as_refs(&args), None);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    let so = text(&out.stdout);
    assert!(so.contains("prefill ") && so.contains(" tok in ") && so.contains("decode 2 tok in "), "{so}");
    assert!(so.contains(" tok/s)\n"), "{so}");
}

#[test]
fn serve_starts_and_answers_health() {
    let model = tiny_model();
    let cwd = TempDir::new("cwd");
    let port = {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let log = cwd.path().join("serve.err");
    let log_file = fs::File::create(&log).unwrap();
    let mut args = common_model_args(model.path());
    args.extend(["--ctx".into(), "128".into(), "--port".into(), port.to_string()]);
    let mut child = Command::new(env!("CARGO_BIN_EXE_jllm"))
        .current_dir(cwd.path())
        .args(["serve"])
        .args(&args)
        .env_remove("JLLM_CONFIG")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::from(log_file))
        .spawn()
        .expect("spawn serve");

    let deadline = Instant::now() + Duration::from_secs(15);
    let mut response = String::new();
    while Instant::now() < deadline {
        if let Ok(mut stream) = TcpStream::connect_timeout(
            &format!("127.0.0.1:{port}").parse().unwrap(),
            Duration::from_millis(200),
        ) {
            let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
            let _ = stream.write_all(
                b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            );
            let mut buf = String::new();
            let _ = stream.read_to_string(&mut buf);
            if buf.contains("\"status\":\"ok\"") {
                response = buf;
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    let _ = child.kill();
    let status = child.wait();
    let err = fs::read_to_string(&log).unwrap_or_default();
    if status.is_err() {
        panic!("serve did not stop cleanly: {err}");
    }
    assert!(
        response.contains("\"status\":\"ok\"") && response.contains("\"model\":\"tiny-qwen2\""),
        "health response: {response:?}\nstderr: {err}"
    );
    assert!(
        err.contains(&format!(
            "Listening on http://127.0.0.1:{port}  (chat UI at /, API at /v1/chat/completions)"
        )),
        "{err}"
    );
    assert!(err.contains("Backend: cpu"), "{err}");
}

#[test]
fn cpu_pin_option_is_validated_and_does_not_change_the_java_usage_text() {
    let cwd = TempDir::new("pin");
    let out = run(cwd.path(), &["--cpu-pin", "bogus"], None);
    assert_eq!(out.status.code(), Some(2), "{}", text(&out.stderr));
    assert!(text(&out.stderr).starts_with("--cpu-pin: "), "{}", text(&out.stderr));
    let out = run(cwd.path(), &["--cpu-pin"], None);
    assert_eq!(out.status.code(), Some(2), "{}", text(&out.stderr));
    assert!(text(&out.stderr).contains("--cpu-pin needs a value"), "{}", text(&out.stderr));
    let out = run(cwd.path(), &["--cpu-pin=off", "--help"], None);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    assert_eq!(text(&out.stderr), format!("CPU pinning: off\n{USAGE}\n"));
    let out = run(cwd.path(), &["--help"], None);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    assert_eq!(text(&out.stderr), format!("{USAGE}\n"));
    let out = run(cwd.path(), &["--cpu-pin", "auto", "--help"], None);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    let err = text(&out.stderr);
    assert!(err.starts_with("CPU pinning: on ("), "{err}");
    assert!(err.ends_with(&format!("{USAGE}\n")), "{err}");
}

#[test]
fn transcribe_tiny_whisper_when_present() {
    let audio_dir = manifest().join("../../../src/test/resources/audio");
    let whisper = audio_dir.join("tiny-whisper");
    if !whisper.join("config.json").is_file() {
        eprintln!(
            "SKIPPED: {} is absent (tiny Whisper fixture lives in the Java test resources)",
            whisper.display()
        );
        return;
    }
    let wav = manifest().join("../../fixtures/server/media/tiny.wav");
    let cwd = TempDir::new("cwd");
    let out = run(
        cwd.path(),
        &[
            "transcribe",
            "--dir",
            audio_dir.to_str().unwrap(),
            "--model",
            "tiny-whisper",
            "--audio",
            wav.to_str().unwrap(),
            "--format",
            "json",
            "--audio.backend",
            "cpu",
            "--audio.ffmpeg",
            "off",
        ],
        None,
    );
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    let so = text(&out.stdout);
    assert!(so.starts_with("{\"text\":"), "json transcript: {so}");
    let err = text(&out.stderr);
    assert!(err.contains("real-time factor") && err.contains("language en"), "{err}");
}

#[test]
fn speak_needs_the_codec_fixture() {
    let codec = manifest().join("../../fixtures/cache/models/WavTokenizer-Large-75-F16.gguf");
    let whisper_like = manifest().join("../../fixtures/cache/models/OuteTTS-0.3-500M/config.json");
    if !codec.is_file() || !whisper_like.is_file() {
        eprintln!(
            "SKIPPED: speak needs the WavTokenizer GGUF and an OuteTTS checkpoint in fixtures/cache/models (absorbs the large media fixtures); run `cargo run -p xtask -- fetch-models` and download OuteAI/OuteTTS-0.3-500M"
        );
        return;
    }
    // With the fixtures present the command would synthesize into a temporary file.
    let cwd = TempDir::new("cwd");
    let out_path = cwd.path().join("hello.wav");
    let out = run(
        cwd.path(),
        &[
            "speak",
            "--model",
            whisper_like.parent().unwrap().to_str().unwrap(),
            "--prompt",
            "Hello",
            "--out",
            out_path.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    assert!(out_path.is_file());
}
