//! Text commands of `Main.java`: `run` (with optional pictures), `chat` and `bench`.

use std::io::{self, BufReader, Write};
use std::time::Instant;

use jllm_base::{Error, Settings};
use jllm_engine::engine::{ChoiceSink, Decoding, Engine, EngineError};
use jllm_engine::loader::{Loaded, ModelLoader};
use jllm_engine::settings::SettingsExt;
use jllm_model::hub::HuggingFaceHub;
use jllm_tokenizer::chat_template::Message;

use crate::cli::{engine_error, DispatchError};
use crate::fmt::{fixed, is_java_blank, java_trim, read_java_line, stats_line};

fn load(s: &Settings, hub: &HuggingFaceHub, model: &str) -> Result<Loaded, DispatchError> {
    Ok(ModelLoader::load(s, hub, model)?)
}

fn gen_err(e: EngineError) -> DispatchError {
    DispatchError::from(engine_error(e))
}

/// `jllm run`: one completion streamed to stdout, statistics to stderr.
pub fn run(s: &Settings, hub: &HuggingFaceHub, model: &str) -> Result<(), DispatchError> {
    let loaded = load(s, hub, model)?;
    let engine = loaded.engine();
    run_with_engine(s, engine)
}

fn run_with_engine(s: &Settings, engine: &Engine) -> Result<(), DispatchError> {
    let text = if s.has("prompt") { s.get("prompt")? } else { "Hello" };
    if s.has("image") {
        return run_with_images(engine, s, text);
    }
    let prompt = if s.has("raw") && s.get_bool("raw")? {
        engine.tokenizer().encode(text)
    } else {
        engine.render_chat(
            &[Message::new("user", text)],
            s.get_bool("chat.thinking")?,
            None,
        )?
    };
    let params = s.sampling()?;
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let mut sink = |t: &str| -> io::Result<()> {
        out.write_all(t.as_bytes())?;
        out.flush()
    };
    let r = engine
        .generate(&prompt, &params, &mut sink, &|| false)
        .map_err(gen_err)?;
    writeln!(out)?;
    eprintln!("{}, finish={}", stats_line(&r.stats), r.finish_reason.as_str());
    Ok(())
}

/// One choice's text sink that writes to stdout and flushes, like Java's `TextSink` in `runWithImages`.
struct PrintSink {
    out: io::Stdout,
}

impl ChoiceSink for PrintSink {
    fn text(&mut self, _index: usize, text: &str) -> io::Result<()> {
        self.out.write_all(text.as_bytes())?;
        self.out.flush()
    }
}

/// `jllm run --image a.png,b.jpg --prompt "..."`: pictures first in the message, in the order given.
fn run_with_images(engine: &Engine, s: &Settings, text: &str) -> Result<(), DispatchError> {
    let mut images: Vec<jllm_media::vision::Rgb> = Vec::new();
    let mut content = String::new();
    let spec = s.get("image")?;
    for f in spec.split(',') {
        if is_java_blank(f) || java_trim(f) == "-" {
            // "-": no picture, the same output path for comparing a text-only prompt
            continue;
        }
        let path = java_trim(f);
        let bytes = std::fs::read(path).map_err(|e| {
            let msg = if e.kind() == io::ErrorKind::NotFound {
                path.to_string()
            } else {
                format!("{path}: {e}")
            };
            DispatchError::from(Error::invalid(format!("--image {f}: {msg}")))
        })?;
        let max_pixels = s.get_long("vision.max-image-pixels")?;
        let rgb = jllm_media::vision::image_decoder::decode_with_limit(&bytes, max_pixels)
            .map_err(|e| DispatchError::from(Error::invalid(format!("--image {f}: {e}"))))?;
        images.push(rgb);
        content.push_str(jllm_media::vision::media_chat::MARK);
    }
    content.push_str(&jllm_media::vision::media_chat::strip_marks(text));
    let t0 = Instant::now();
    let mp = jllm_media::vision::media_chat::render(
        engine,
        &[Message::new("user", content)],
        s.get_bool("chat.thinking")?,
        &images,
    )?;
    let debug = std::env::var("JLLM_VISION_DEBUG").is_ok_and(|v| v.eq_ignore_ascii_case("true"));
    if debug {
        let mut sb = String::new();
        let tk = mp.tokens();
        let mut i = 0usize;
        while i < tk.len() {
            match mp.span_at(i) {
                Some(sp) if sp.start == i => {
                    sb.push_str(&format!(" <image {}>", sp.length));
                    i += sp.length;
                }
                _ => {
                    sb.push_str(&format!(" {}", tk[i]));
                    i += 1;
                }
            }
        }
        eprintln!("prompt:{sb}");
    }
    // `MediaVision` does not expose the VisionContext counters yet; until the projector is wired into the loader
    // these lines are unreachable for a text-only CPU build anyway.
    let encode_ms = 0.0f64;
    let encoded_new = 0usize;
    eprintln!(
        "{} image(s) -> {} prompt tokens, {} ms to encode ({} new)",
        images.len(),
        mp.len(),
        fixed(encode_ms, 0),
        encoded_new
    );
    let params = s.sampling()?;
    let decoding = if debug {
        Decoding {
            logprobs: true,
            top_logprobs: 5,
            ..Decoding::none()
        }
    } else {
        Decoding::none()
    };
    let mut sink = PrintSink { out: io::stdout() };
    let results = engine
        .generate_media(&mp, &params, &decoding, 1, Some(&mut sink), &|| false)
        .map_err(gen_err)?;
    let r = &results[0];
    println!();
    if debug {
        if let Some(first) = r.logprobs.as_ref().and_then(|l| l.first()) {
            let mut sb = String::from("top5 at the first position:");
            for i in 0..first.top_tokens.len() {
                let tok = first.top_tokens[i];
                let s = engine.tokenizer().decode(&[tok]);
                sb.push_str(&format!(
                    "\n  {} {} '{}'",
                    tok,
                    fixed(f64::from(first.top_logprobs[i]), 5),
                    s
                ));
            }
            eprintln!("{sb}");
        }
        let mut ids = String::from("tokens:");
        for t in &r.tokens {
            ids.push_str(&format!(" {t}"));
        }
        eprintln!("{ids}");
    }
    eprintln!(
        "{}, finish={}, total {} ms",
        stats_line(&r.stats),
        r.finish_reason.as_str(),
        t0.elapsed().as_millis()
    );
    Ok(())
}

/// `jllm chat`: terminal REPL with history, `/clear` and `/quit`.
pub fn chat(s: &Settings, hub: &HuggingFaceHub, model: &str) -> Result<(), DispatchError> {
    let loaded = load(s, hub, model)?;
    let engine = loaded.engine();
    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());
    let mut history: Vec<Message> = Vec::new();
    if let Some(system) = s.opt("chat.system")? {
        history.push(Message::new("system", system));
    }
    let think = s.get_bool("chat.thinking")?;
    let params = s.sampling()?;
    eprintln!("Type a message, /clear to reset, /quit to exit.");
    let stdout = io::stdout();
    let mut out = stdout.lock();
    loop {
        write!(out, "\n> ")?;
        out.flush()?;
        let Some(line) = read_java_line(&mut reader)? else {
            break;
        };
        let t = java_trim(&line);
        if t == "/quit" {
            break;
        }
        if t == "/clear" {
            history.clear();
            continue;
        }
        if is_java_blank(&line) {
            continue;
        }
        history.push(Message::new("user", line));
        let prompt = engine.render_chat(&history, think, None)?;
        let r = engine
            .generate(
                &prompt,
                &params,
                &mut |t: &str| -> io::Result<()> {
                    out.write_all(t.as_bytes())?;
                    out.flush()
                },
                &|| false,
            )
            .map_err(gen_err)?;
        writeln!(out)?;
        eprintln!("[{}]", stats_line(&r.stats));
        history.push(Message::new("assistant", r.text));
    }
    Ok(())
}

/// `jllm bench`: a repeated sentence, a warm-up, then `bench.rounds` timed rounds after evicting the prefix cache.
pub fn bench(s: &Settings, hub: &HuggingFaceHub, model: &str) -> Result<(), DispatchError> {
    let loaded = load(s, hub, model)?;
    let engine = loaded.engine();
    let mut sb = String::new();
    for _ in 0..s.get_int("bench.prompt-repeat")? {
        sb.push_str("The quick brown fox jumps over the lazy dog. ");
    }
    let prompt = engine.render_chat(&[Message::new("user", sb)], false, None)?;
    let p = s.sampling()?.with_max_tokens(s.get_int("bench.max-tokens")?);
    let mut null = |_: &str| -> io::Result<()> { Ok(()) };
    engine
        .generate(&prompt, &p, &mut null, &|| false)
        .map_err(gen_err)?; // warm-up
    for i in 0..s.get_int("bench.rounds")? {
        engine
            .generate_str(&format!("warm {i}"), &p.with_max_tokens(1), &mut null, &|| false)
            .map_err(gen_err)?; // evict prefix cache
        let r = engine
            .generate(&prompt, &p, &mut null, &|| false)
            .map_err(gen_err)?;
        let st = &r.stats;
        let new_prompt = st.prompt_tokens as i64 - st.cached_tokens as i64;
        let prefill_tps = new_prompt as f64 / (st.prefill_ms / 1000.0);
        println!(
            "prefill {} tok in {} ms ({} tok/s), decode {} tok in {} ms ({} tok/s)",
            new_prompt,
            fixed(st.prefill_ms, 0),
            fixed(prefill_tps, 1),
            st.generated_tokens,
            fixed(st.decode_ms, 0),
            fixed(st.tok_per_sec(), 1)
        );
    }
    Ok(())
}
