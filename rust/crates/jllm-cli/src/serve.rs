//! `jllm serve`: the HTTP/OpenAI server of `Main.serve` on `ApiServer` + `SlotPool` + optional media routes.

use std::path::PathBuf;
use std::sync::Arc;

use jllm_base::{Error, Result, Settings};
use jllm_engine::engine::admission;
use jllm_engine::engine::{Engine, SlotPool};
use jllm_engine::loader::ModelLoader;
use jllm_engine::settings::SettingsExt;
use jllm_model::hub::HuggingFaceHub;
use jllm_server::api::Options as ApiOptions;
use jllm_server::audio_routes::{
    AudioModels as ServerAudioModels, AudioRoutes, AudioSettings as ServerAudioSettings,
    SpeechModel as ServerSpeechModel, SpeechOptions as ServerSpeechOptions,
    SpeechToText as ServerSpeechToText,
};
use jllm_server::image_http::{ImageHttp, MediaImagePipeline};
use jllm_server::video_http::{MediaVideoEncoder, MediaVideoPipeline, VideoConfig, VideoHttp};
use jllm_server::ApiServer;

use crate::cli::{engine_error, DispatchError};

/// `Main.serve`.
pub fn serve(s: &Settings, hub: &HuggingFaceHub, model: &str) -> Result<(), DispatchError> {
    jllm_media::vision::vision_context::install_loader();
    let image_source = s.opt("image.model")?.map(str::to_string);
    let video_source = if s.get_bool("video.enabled")? {
        s.opt("video.model")?.map(str::to_string)
    } else {
        None
    };
    let text_model = model != "none";
    if !text_model && image_source.is_none() && video_source.is_none() {
        return Err(Error::invalid("--model none needs --image.model or --video.model").into());
    }

    let port = s.get_int("server.port")?;
    let host = s.get("server.host")?;
    let as_media = jllm_media::audio::AudioSettings::of(s)?;
    let audio = !as_media.stt_model.is_empty() || !as_media.tts_model.is_empty();
    let mut max_body = if audio {
        s.get_long("server.max-body-bytes")?
            .max(as_media.max_upload_bytes)
    } else {
        s.get_long("server.max-body-bytes")?
    };
    if video_source.is_some() {
        // /v1/videos/encode takes the frames of a clip as base64 pictures
        max_body = max_body.max(64 << 20);
    }
    let cors = s.opt("server.cors-origin")?.map(str::to_string);
    let http = jllm_server::Options::new(
        s.get_int("server.read-timeout-ms")?,
        s.get_int("server.write-timeout-ms")?,
        s.get_int("server.max-connections")?,
        max_body,
        cors.as_deref(),
    )?;
    let api_options = ApiOptions {
        sampling: s.sampling()?,
        thinking_default: s.get_bool("chat.thinking")?,
        max_prompt_bytes: s.get_long("engine.max-prompt-bytes")?,
        request_timeout_ms: s.get_long("server.request-timeout-ms")?,
        http,
    };

    let slots_count = s.get_int("server.slots")?;
    let mut loaded = if text_model {
        Some(ModelLoader::load_slots(s, hub, model, slots_count)?)
    } else {
        None
    };

    let mut engines: Vec<Arc<Engine>> = Vec::new();
    let slot_pool: Option<Arc<SlotPool>> = if let Some(l) = &loaded {
        engines.push(l.engine_arc());
        for _ in 1..slots_count {
            engines.push(Arc::new(ModelLoader::extra_engine(s, l)?));
        }
        let mixed = if ModelLoader::mixed_wanted(s, &l.weights().arch)? {
            Some(admission::Config {
                max_running: usize::try_from(s.get_int("engine.max-running")?).unwrap_or(0),
                preempt: s.get_bool("engine.preempt")?,
                session_max: usize::try_from(s.get_int("engine.session-max-running")?).unwrap_or(0),
                age_promote: s.get_long("engine.age-promote-ms")?.saturating_mul(1_000_000),
            })
        } else {
            None
        };
        let pool = SlotPool::new(engines.clone(), mixed, None, model).map_err(engine_error)?;
        pool.enable_paged_housekeeping(s.get_long("server.kv-idle-release-seconds")?.max(0) as u64);
        if slots_count > 1 {
            let engine = &engines[0];
            let ctx = engine.model().context_length();
            let paged = if engine.is_paged() {
                ", paged KV cache shared through its prefix tree"
            } else {
                ", own KV caches"
            };
            let batch = if engine.is_batched() {
                match engine.batch_group() {
                    Some(g) if g.mixed() => ", mixed scheduler (one queue, mixed passes)",
                    Some(_) => ", decode steps batched across slots",
                    None => ", decoding one slot at a time",
                }
            } else {
                ", decoding one slot at a time"
            };
            eprintln!(
                "Slots: {slots_count} engines on the shared weights, context {ctx} each{paged}{batch}"
            );
        }
        Some(Arc::new(pool))
    } else {
        None
    };
    // Take the first engine's Arc out of Loaded so dropping the handle does not close a slot the server uses.
    if let Some(l) = loaded.take() {
        drop(l.into_engine());
    }

    // D4 / D6 media pipelines (Java loads them after the text model and slots, before binding the server).
    let images: Option<Arc<ImageHttp>> = match &image_source {
        Some(source) => {
            let pipe = jllm_media::diffusion::image_models::load(s, hub, source)?;
            let id = jllm_media::diffusion::image_models::default_id(source);
            let description = pipe.description();
            let http = Arc::new(ImageHttp::new(Arc::new(MediaImagePipeline::new(pipe)), &id));
            eprintln!("Image model {id}: {description}");
            Some(http)
        }
        None => None,
    };
    let videos: Option<Arc<VideoHttp>> = match &video_source {
        Some(source) => {
            let pipe = jllm_media::diffusion::video_models::load(s, hub, source)?;
            let id = jllm_media::diffusion::video_models::default_id(source);
            let description = pipe.description();
            let ffmpeg = jllm_media::diffusion::video_encoder::resolve_ffmpeg(Some(s.get("video.ffmpeg")?));
            let cfg = VideoConfig { ffmpeg, default_format: s.get("video.format")?.to_string() };
            let http = Arc::new(VideoHttp::with_encoder(
                Arc::new(MediaVideoPipeline::new(pipe)),
                Arc::new(MediaVideoEncoder),
                &id,
                cfg,
            ));
            eprintln!("Video model {id}: {description}");
            Some(http)
        }
        None => None,
    };

    let server = ApiServer::on_slots(
        slot_pool.clone(),
        model,
        host,
        u16::try_from(port).map_err(|_| Error::invalid(format!("server.port must be 0..65535, got '{port}'")))?,
        api_options,
    )?;
    if let Some(img) = &images {
        server.with_images(img.clone());
    }
    if let Some(vid) = &videos {
        server.with_video(vid.clone());
    }
    server.image_limits(
        s.get_long("vision.max-image-bytes")?,
        s.get_long("vision.max-image-pixels")?,
        s.get_bool("vision.allow-private-urls")?,
    );

    if audio {
        let models = Arc::new(ServerAudioModels::new());
        for repo in [&as_media.stt_model, &as_media.tts_model] {
            if !repo.is_empty() {
                let description = load_audio_model(s, hub, repo, &as_media, &models)?;
                eprintln!("Audio model {description}");
            }
        }
        let routes = AudioRoutes::new(
            models,
            jllm_media::audio::AudioDecoder::new(&as_media.ffmpeg, as_media.max_seconds),
            ServerAudioSettings::from_settings(s)?,
        );
        server.set_audio(Arc::new(routes));
    }

    eprintln!(
        "Listening on http://{host}:{}  (chat UI at /, API at /v1/chat/completions{}{})",
        server.port(),
        if images.is_some() { ", /v1/images/generations" } else { "" },
        if videos.is_some() { ", /v1/videos/generations" } else { "" }
    );
    server.serve();
    server.close();
    drop(server);
    drop(images);
    drop(videos);
    if let Some(pool) = &slot_pool {
        pool.stop();
    }
    for e in engines.iter().skip(1) {
        e.close();
    }
    if let Some(e) = engines.first() {
        e.close();
    }
    Ok(())
}

/// Loads one audio model into the server registry, as `Main.serve` does through `AudioCli.load`.
fn load_audio_model(
    s: &Settings,
    hub: &HuggingFaceHub,
    repo: &str,
    a: &jllm_media::audio::AudioSettings,
    models: &ServerAudioModels,
) -> Result<String> {
    let dir = PathBuf::from(s.get("model.dir")?).join(repo.replace('/', "_"));
    if !dir.join("config.json").is_file() {
        let ls = s.with(&[("model.repo", repo), ("model.gguf-file", ""), ("model.gguf-quant", "")])?;
        let _ = ModelLoader::download(&ls, hub, repo)?;
    }
    match jllm_media::audio::AudioModels::detect(&dir) {
        Some(jllm_media::audio::Kind::SpeechToText) => {
            let threads = jllm_media::audio::AudioSettings::cpu_threads(s)?.max(1) as usize;
            let m = jllm_media::audio::WhisperModel::load(
                &dir,
                &a.backend,
                threads,
                a.resident_mb,
                &a.metal_decoder,
            )?;
            let cfg = &m.weights().cfg;
            let description = format!(
                "Whisper {}-wide, {}+{} layers, {}",
                cfg.d_model,
                cfg.enc_layers,
                cfg.dec_layers,
                if m.multilingual() { "multilingual" } else { "English only" }
            );
            models.add_stt(repo, repo, Arc::new(SttAdapter { inner: m }))?;
            Ok(description)
        }
        Some(jllm_media::audio::Kind::TextToSpeech) => {
            let m = jllm_media::audio::OuteTts::load(s, hub, &dir)?;
            let description = jllm_media::audio::SpeechModel::describe(&m);
            models.add_tts(repo, repo, &description, Arc::new(TtsAdapter { inner: Arc::new(m) }))?;
            Ok(description)
        }
        None => Err(Error::invalid(format!(
            "{} is not an audio model",
            dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
        ))),
    }
}

struct SttAdapter {
    inner: jllm_media::audio::WhisperModel,
}

impl ServerSpeechToText for SttAdapter {
    fn backend(&self) -> String {
        self.inner.backend_name().to_string()
    }

    fn description(&self) -> String {
        let cfg = &self.inner.weights().cfg;
        format!(
            "Whisper {}-wide, {}+{} layers, {}",
            cfg.d_model,
            cfg.enc_layers,
            cfg.dec_layers,
            if self.inner.multilingual() { "multilingual" } else { "English only" }
        )
    }

    fn transcribe(
        &self,
        audio: &[f32],
        o: &jllm_media::audio::Options,
        hooks: &mut dyn jllm_media::audio::TranscribeHooks,
    ) -> Result<jllm_media::audio::Transcript> {
        let tr = self.inner.transcriber()?;
        tr.transcribe(audio, o, hooks)
    }
}

struct TtsAdapter {
    inner: Arc<dyn jllm_media::audio::SpeechModel>,
}

impl ServerSpeechModel for TtsAdapter {
    fn sample_rate(&self) -> i32 {
        self.inner.sample_rate()
    }

    fn voices(&self) -> Vec<String> {
        self.inner.voices()
    }

    fn describe(&self) -> String {
        self.inner.describe()
    }

    fn synthesize(
        &self,
        text: &str,
        voice: Option<&str>,
        o: &ServerSpeechOptions,
        hooks: &mut dyn jllm_media::audio::SpeechHooks,
    ) -> Result<Vec<f32>> {
        let o = jllm_media::audio::SpeechOptions {
            speed: o.speed,
            temperature: o.temperature,
            seed: o.seed,
            max_frames: o.max_frames,
        };
        self.inner.synthesize(text, voice, &o, hooks)
    }
}
