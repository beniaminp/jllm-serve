//! Port of the media HTTP routes (SV4): `Multipart` (both Java readers), `ImageHttp` / `ImageApi`, `VideoHttp` /
//! `VideoApi` and `AudioRoutes` / `AudioApi` validation and replay cases.
//!
//! Tiny committed fixtures live under `fixtures/server/media/`; tests skip with a `SKIPPED:` message when absent.
//! The diffusion / video / TTS models are unported work packages, so fake pipeline values exercise the response
//! formats and the unavailable boundaries return explicit errors naming WP D4 / D6 / A4.

mod common;

use jllm_base::{json, Error, Value};
use jllm_media::audio::encoder;
use jllm_media::audio::whisper_transcriber::{Options as TranscribeOptions, TranscribeHooks};
use jllm_media::audio::{wav, AudioDecoder, Segment, SpeechHooks, Transcript};
use jllm_server::api::{ApiServer, Options as ApiOptions};
use jllm_server::audio_routes::{
    AudioEntry, AudioKind, AudioModels, AudioRoutes, AudioSettings, SpeechModel, SpeechOptions, SpeechToText,
    WhisperModel as ServerWhisperModel,
};
use jllm_server::image_http::{
    ImageDefaults, ImageGeneration, ImageHttp, ImageOutput, ImagePipeline, ImageProgress, ImageRequest, ImageTimings,
    MediaImagePipeline, PipelineError, UnavailableImagePipeline,
};
use jllm_server::multipart;
use jllm_server::video_http::{
    GeneratedClip, ImageFrame, MediaVideoEncoder, MediaVideoPipeline, UnavailableVideoPipeline, VideoConfig,
    VideoDefaults, VideoEncoder, VideoFormat, VideoHttp, VideoPipeline, VideoProgress, VideoRequest, VideoTimings,
};
use std::collections::HashMap;
use std::io::Write;
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use jllm_engine::sampling::SamplingParams;
use jllm_server::Options;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/server/media")
}

fn require(name: &str) -> Option<Vec<u8>> {
    let p = fixtures().join(name);
    if !p.is_file() {
        eprintln!("SKIPPED: fixture {} not present", p.display());
        return None;
    }
    Some(std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display())))
}

fn require_str(path: &PathBuf) -> Option<String> {
    if !path.is_file() {
        eprintln!("SKIPPED: fixture {} not present", path.display());
        return None;
    }
    Some(std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
}

struct Resp {
    status: u16,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}
impl Resp {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
    fn header(&self, k: &str) -> &str {
        self.headers.get(k).map(String::as_str).unwrap_or("")
    }
}

fn http(port: u16, method: &str, path: &str, content_type: Option<&str>, body: &[u8]) -> Resp {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
    let mut head = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    if let Some(ct) = content_type {
        head.push_str(&format!("Content-Type: {ct}\r\n"));
    }
    if !body.is_empty() || method == "POST" {
        head.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    head.push_str("\r\n");
    s.write_all(head.as_bytes()).unwrap();
    s.write_all(body).unwrap();
    let raw = common::read_to_end(&mut s);
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n").expect("header end");
    let h = String::from_utf8_lossy(&raw[..split]).into_owned();
    let status: u16 = h.split(' ').nth(1).unwrap().parse().unwrap();
    let mut headers = HashMap::new();
    for line in h.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_lowercase(), v.trim().to_string());
        }
    }
    let mut b = raw[split + 4..].to_vec();
    if headers.get("transfer-encoding").map(String::as_str) == Some("chunked") {
        let mut decoded = Vec::new();
        let mut i = 0usize;
        loop {
            let line_end = b[i..].windows(2).position(|w| w == b"\r\n").map(|p| i + p).unwrap_or(b.len());
            let size_text = String::from_utf8_lossy(&b[i..line_end]);
            let size = usize::from_str_radix(size_text.trim().split(';').next().unwrap_or("0"), 16).unwrap_or(0);
            i = line_end + 2;
            if size == 0 {
                break;
            }
            decoded.extend_from_slice(&b[i..i + size]);
            i += size + 2;
        }
        b = decoded;
    }
    Resp { status, headers, body: b }
}


type PartSpec<'a> = (&'a str, Option<&'a str>, Option<&'a str>, &'a [u8]);

fn multipart_body(boundary: &str, parts: &[PartSpec<'_>]) -> Vec<u8> {
    let mut out = Vec::new();
    for (name, filename, ctype, data) in parts {
        out.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        let mut disp = format!("Content-Disposition: form-data; name=\"{name}\"");
        if let Some(f) = filename {
            disp.push_str(&format!("; filename=\"{f}\""));
        }
        out.extend_from_slice(disp.as_bytes());
        out.extend_from_slice(b"\r\n");
        if let Some(c) = ctype {
            out.extend_from_slice(format!("Content-Type: {c}\r\n").as_bytes());
        }
        out.extend_from_slice(b"\r\n");
        out.extend_from_slice(data);
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    out
}

struct Server {
    inner: Arc<ApiServer>,
}
impl Server {
    fn new(configure: impl FnOnce(&ApiServer)) -> Server {
        let http_opts = Options::new(1000, 1000, 16, 8 * 1024 * 1024, None).unwrap();
        let opts = ApiOptions {
            sampling: SamplingParams::defaults(),
            thinking_default: false,
            max_prompt_bytes: 0,
            request_timeout_ms: 0,
            http: http_opts,
        };
        let s = Arc::new(ApiServer::on_slots(None, "test-model", "127.0.0.1", 0, opts).unwrap());
        configure(&s);
        let s2 = s.clone();
        thread::spawn(move || s2.serve());
        Server { inner: s }
    }
}
impl Drop for Server {
    fn drop(&mut self) {
        self.inner.close();
    }
}

// ------------------------------------------------------------------ Multipart

#[test]
fn multipart_audio_and_diffusion_rules() {
    // AudioTest.multipart()
    let b = "----XYZ";
    let mut body = Vec::new();
    body.extend_from_slice(format!("--{b}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a b.wav\"\r\nContent-Type: audio/wav\r\n\r\n").as_bytes());
    body.extend_from_slice(b"RIFF\r\n\0\x01--x");
    body.extend_from_slice(format!("\r\n--{b}--\r\n").as_bytes());
    let parts = multipart::parse(&format!("multipart/form-data; boundary={b}"), &body).unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(multipart::field(&parts, "model").as_deref(), Some("whisper-1"), "multipart text field");
    let f = multipart::find(&parts, "file").unwrap();
    assert_eq!(f.filename.as_deref(), Some("a b.wav"));
    assert_eq!(f.content_type.as_deref(), Some("audio/wav"));
    assert_eq!(f.data, b"RIFF\r\n\0\x01--x", "multipart file part keeps binary data");
    assert!(multipart::is(Some("multipart/form-data; boundary=x")) && !multipart::is(Some("application/json")), "multipart content type");
    // errors of the strict reader
    assert!(multipart::parse("multipart/form-data", b"").unwrap_err().contains("without a boundary"));
    assert!(multipart::parse("multipart/form-data; boundary=x", b"junk").unwrap_err().contains("boundary not found"));
    assert!(multipart::parse(
        "multipart/form-data; boundary=x",
        b"--x\r\nContent-Disposition: form-data; name=\"a\"\r\n\r\nvalue"
    )
    .unwrap_err()
    .contains("not terminated"));
    // escaped quotes and LF-only lines (audio reader)
    let lf = b"--x\nContent-Disposition: form-data; name=\"a\\\"b\"\n\nhi\n--x--\n";
    let p = multipart::parse("multipart/form-data; boundary=\"x\"", lf).unwrap();
    assert_eq!(p.len(), 1);
    assert_eq!(p[0].name, "a\"b");
    assert_eq!(p[0].text(), "hi");

    // diffusion reader: quoted boundary, first part of a repeated name, CRLF, lenient on garbage
    assert_eq!(multipart::boundary(Some("multipart/form-data; boundary=\"abc\"")).as_deref(), Some("abc"));
    assert_eq!(multipart::boundary(Some("application/json")), None);
    let body = b"--b\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nfirst\r\n--b\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nsecond\r\n--b\r\nContent-Disposition: form-data; name=\"image[]\"; filename=\"i.png\"\r\nContent-Type: image/png\r\n\r\nPNG\r\n--b--\r\n";
    let p = multipart::parse_form(body, "b");
    assert_eq!(p.len(), 2);
    assert_eq!(p[0].name, "prompt");
    assert_eq!(p[0].text(), "first");
    assert_eq!(p[1].name, "image[]");
    assert_eq!(p[1].data, b"PNG");
    assert!(multipart::parse_form(b"no boundary here", "b").is_empty());
}

// ------------------------------------------------------------------ ImageHttp

fn tiny_png() -> Option<Vec<u8>> {
    require("tiny.png")
}

struct FakeImage {
    seen: Mutex<Vec<ImageRequest>>,
    png: Vec<u8>,
}
impl ImagePipeline for FakeImage {
    fn description(&self) -> String {
        "fake diffusion".into()
    }
    fn defaults(&self) -> ImageDefaults {
        ImageDefaults { steps: 4, guidance: 0.0, size: 64, scheduler: "euler".into(), distilled: true }
    }
    fn size_multiple(&self) -> i32 {
        32
    }
    fn has_inpaint_unet(&self) -> bool {
        true
    }
    fn generate(&self, req: &ImageRequest, n: usize, listener: &mut dyn ImageProgress) -> Result<ImageGeneration, PipelineError> {
        self.seen.lock().unwrap().push(req.clone());
        if listener.cancelled() {
            return Err(PipelineError::Cancelled);
        }
        for k in 0..n {
            for step in 1..=req.steps {
                let preview = listener.wants_preview().then(|| ImageOutput {
                    width: 2,
                    height: 2,
                    png: self.png.clone(),
                });
                listener.progress(k, step, req.steps, preview.as_ref());
            }
        }
        let images = (0..n)
            .map(|_| ImageOutput { width: req.width as u32, height: req.height as u32, png: self.png.clone() })
            .collect();
        Ok(ImageGeneration { images, timings: ImageTimings { text_s: 0.1, unet_s: 0.2, vae_s: 0.3 } })
    }
}

#[test]
fn image_http_protocol_and_validation() {
    let Some(png) = tiny_png() else { return };
    let fake = Arc::new(FakeImage { seen: Mutex::new(Vec::new()), png: png.clone() });
    let img = Arc::new(ImageHttp::new(fake.clone(), "img-model"));
    let srv = Server::new(|s| {
        s.with_images(img.clone());
    });
    let port = srv.inner.port();
    // health and models
    let r = http(port, "GET", "/health", None, b"");
    assert_eq!(r.status, 200);
    assert_eq!(r.text(), "{\"status\":\"ok\",\"model\":\"test-model\"}");
    let r = http(port, "GET", "/v1/models", None, b"");
    let j = json::parse(&r.text()).unwrap();
    let data = j.get("data").and_then(|v| v.as_array()).unwrap();
    assert_eq!(data.len(), 1);
    let mo = &data[0];
    assert_eq!(mo.get("id").and_then(|v| v.as_str()), Some("img-model"));
    assert_eq!(mo.get("kind").and_then(|v| v.as_str()), Some("image"));
    assert_eq!(
        json::write(mo),
        "{\"id\":\"img-model\",\"object\":\"model\",\"owned_by\":\"jllm-serve\",\"kind\":\"image\",\"description\":\"fake diffusion\",\"defaults\":{\"steps\":4,\"guidance\":0.0,\"size\":64,\"scheduler\":\"euler\",\"distilled\":true},\"size_multiple\":32,\"inpainting_unet\":true}"
    );
    // CORS preflight
    let r = http(port, "OPTIONS", "/v1/images/generations", None, b"");
    assert_eq!(r.status, 204);

    // generation b64_json
    let req = "{\"prompt\":\"a cat\",\"size\":\"64x32\",\"n\":2,\"seed\":42,\"steps\":2,\"guidance\":0}";
    let r = http(port, "POST", "/v1/images/generations", Some("application/json"), req.as_bytes());
    assert_eq!(r.status, 200, "{}", r.text());
    let j = json::parse(&r.text()).unwrap();
    assert_eq!(j.get("model").and_then(|v| v.as_str()), Some("img-model"));
    let data = j.get("data").and_then(|v| v.as_array()).unwrap();
    assert_eq!(data.len(), 2);
    assert_eq!(data[0].get("seed").and_then(|v| v.as_i64()), Some(42));
    assert_eq!(data[1].get("seed").and_then(|v| v.as_i64()), Some(43));
    assert_eq!(data[0].get("width").and_then(|v| v.as_i64()), Some(64));
    assert_eq!(data[0].get("height").and_then(|v| v.as_i64()), Some(32));
    assert_eq!(data[0].get("revised_prompt").and_then(|v| v.as_str()), Some("a cat"));
    assert!(data[0].get("b64_json").and_then(|v| v.as_str()).is_some());
    assert_eq!(json::write(j.get("usage").unwrap()), "{\"images\":2,\"steps\":2}");
    assert_eq!(
        json::write(j.get("timing").unwrap()),
        "{\"seconds\":0.0,\"text_s\":0.1,\"unet_s\":0.2,\"vae_s\":0.3}"
    );
    // request fields reached the pipeline
    {
        let seen = fake.seen.lock().unwrap();
        let rq = seen.last().unwrap();
        assert_eq!(rq.width, 64);
        assert_eq!(rq.height, 32);
        assert_eq!(rq.steps, 2);
        assert_eq!(rq.seed, 42);
        assert_eq!(rq.scheduler, "euler");
        assert_eq!(rq.strength, 0.8);
    }

    // response_format url and GET /v1/images/files/<id>.png
    let req = "{\"prompt\":\"a dog\",\"size\":\"64x64\",\"seed\":1,\"response_format\":\"url\"}";
    let r = http(port, "POST", "/v1/images/generations", Some("application/json"), req.as_bytes());
    assert_eq!(r.status, 200);
    let j = json::parse(&r.text()).unwrap();
    let url = j.get("data").unwrap().as_array().unwrap()[0].get("url").and_then(|v| v.as_str()).unwrap().to_string();
    assert!(url.starts_with("http://localhost/v1/images/files/") && url.ends_with(".png"), "{url}");
    let path = url.trim_start_matches("http://localhost");
    let r = http(port, "GET", path, None, b"");
    assert_eq!((r.status, r.header("content-type")), (200, "image/png"));
    assert_eq!(r.header("cache-control"), "private, max-age=3600");
    assert_eq!(r.body, png);
    let r = http(port, "GET", "/v1/images/files/nope.png", None, b"");
    assert_eq!(r.status, 404);
    assert_eq!(r.text(), "{\"error\":{\"message\":\"no such image (it may have been evicted)\",\"type\":\"not_found\"}}");

    // streaming: progress, partial_image, completed, done, [DONE]
    let req = "{\"prompt\":\"a bird\",\"size\":\"64x64\",\"seed\":1,\"steps\":2,\"stream\":true}";
    let r = http(port, "POST", "/v1/images/generations", Some("application/json"), req.as_bytes());
    assert_eq!(r.status, 200);
    let t = r.text();
    assert!(r.header("transfer-encoding") == "chunked");
    assert!(t.contains("\"type\":\"image_generation.progress\",\"image\":0,\"step\":1,\"steps\":2"), "stream body: {t}");
    assert!(t.contains("\"type\":\"image_generation.partial_image\""));
    assert!(t.contains("\"type\":\"image_generation.completed\",\"image\":0"), "stream body: {t}");
    assert!(t.contains("\"type\":\"image_generation.done\""));
    assert!(t.ends_with("data: [DONE]\n\n"));

    // multipart edits: image as a part, repeated fields first wins, [] stripped
    let b = "----img";
    let body = multipart_body(
        b,
        &[
            ("prompt", None, None, b"edit me"),
            ("size", None, None, b"64x64"),
            ("seed", None, None, b"7"),
            ("stream", None, None, b"false"),
            ("image", Some("in.png"), Some("image/png"), &png),
            ("image", Some("again.png"), Some("image/png"), &png),
        ],
    );
    let r = http(port, "POST", "/v1/images/edits", Some(&format!("multipart/form-data; boundary={b}")), &body);
    assert_eq!(r.status, 200, "{}", r.text());
    let j = json::parse(&r.text()).unwrap();
    assert_eq!(j.get("data").unwrap().as_array().unwrap()[0].get("seed").and_then(|v| v.as_i64()), Some(7));
    {
        let seen = fake.seen.lock().unwrap();
        let rq = seen.last().unwrap();
        assert!(rq.init.is_some());
        assert_eq!(rq.width, 64);
        assert_eq!(rq.height, 64);
    }

    // validation: prompt required, n range, response_format, size, upscale, scheduler, step range, strength, mask
    let bad: &[(&str, &str, &str)] = &[
        ("/v1/images/generations", "{\"prompt\":\"  \"}", "prompt is required"),
        ("/v1/images/generations", "{\"prompt\":\"x\",\"n\":11}", "n must be 1 to 10"),
        ("/v1/images/generations", "{\"prompt\":\"x\",\"response_format\":\"png\"}", "response_format must be b64_json or url"),
        ("/v1/images/generations", "{\"prompt\":\"x\",\"size\":\"abc\"}", "size must look like 512x512"),
        ("/v1/images/generations", "{\"prompt\":\"x\",\"size\":\"65x64\"}", "size must be a multiple of 32 on both sides for this model, got 65x64"),
        ("/v1/images/generations", "{\"prompt\":\"x\",\"upscale\":2}", "upscale needs an image"),
        ("/v1/images/generations", "{\"prompt\":\"x\",\"scheduler\":\"nope\"}", "unknown scheduler 'nope'"),
        ("/v1/images/generations", "{\"prompt\":\"x\",\"steps\":0}", "steps must be 1..200"),
        ("/v1/images/generations", "{\"prompt\":\"x\",\"guidance\":51}", "guidance must be 0..50"),
        ("/v1/images/generations", "{\"prompt\":\"x\",\"size\":\"2048x2112\"}", "images larger than 2048x2048 pixels are not supported"),
        ("/v1/images/edits", "{\"prompt\":\"x\"}", "image is required"),
        ("/v1/images/generations", "{\"prompt\":\"x\",\"mask\":\"iVBORw0KGgoAAAANSUhEUgAAAAQAAAAECAIAAAAmkwkpAAAAEElEQVR4nGP4z8AARwzEcQCukw/x0F8jngAAAABJRU5ErkJggg==\"}", "a mask needs an image"),
        ("/v1/images/generations", "{\"prompt\":\"x\",\"image\":\"http://x/a.png\"}", "as a URL is not supported"),
        ("/v1/images/generations", "{\"prompt\":\"x\",\"image\":\"a\"}", "is not valid base64"),
        ("/v1/images/generations", "{\"prompt\":\"x\",\"n\":\"two\"}", "n must be a number"),
    ];
    for (path, req, needle) in bad {
        let r = http(port, "POST", path, Some("application/json"), req.as_bytes());
        assert_eq!(r.status, 400, "{path} {req}: {}", r.text());
        assert!(r.text().contains(needle), "{path} {req}: expected {needle} in {}", r.text());
    }
    // 405 / 415 / 400 invalid JSON
    let r = http(port, "GET", "/v1/images/generations", None, b"");
    assert_eq!(r.status, 405);
    assert!(r.text().contains("use POST"));
    let r = http(port, "POST", "/v1/images/generations", Some("text/plain"), b"{}");
    assert_eq!(r.status, 415);
    let r = http(port, "POST", "/v1/images/generations", Some("application/json"), b"{bad");
    assert_eq!(r.status, 400);
    assert!(r.text().contains("invalid request body:"));

    // the unavailable boundary names WP D4
    let img_u = Arc::new(ImageHttp::new(
        Arc::new(UnavailableImagePipeline {
            description: "unported".into(),
            defaults: ImageDefaults { steps: 25, guidance: 7.5, size: 512, scheduler: "dpmpp_2m_karras".into(), distilled: false },
            size_multiple: 64,
            has_inpaint_unet: false,
        }),
        "img",
    ));
    let srv2 = Server::new(|s| {
        s.with_images(img_u);
    });
    let r = http(srv2.inner.port(), "POST", "/v1/images/generations", Some("application/json"), b"{\"prompt\":\"x\",\"size\":\"64x64\"}");
    assert_eq!(r.status, 500);
    assert!(r.text().contains("WP D4"), "{}", r.text());
    // and validation still comes first
    let r = http(srv2.inner.port(), "POST", "/v1/images/generations", Some("application/json"), b"{}");
    assert_eq!(r.status, 400);
}

// ------------------------------------------------------------------ image end-to-end (real D4 pipeline)

#[test]
fn image_http_generates_through_the_real_tiny_diffusers_pipeline() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/media/diffusion/repo/tiny-sd");
    if !dir.join("unet/diffusion_pytorch_model.safetensors").is_file() {
        eprintln!("SKIPPED: tiny-sd diffusers fixture is absent at {}", dir.display());
        return;
    }
    let dir_s = dir.to_str().unwrap().to_string();
    let args: Vec<(&str, &str)> = vec![
        ("image.backend", "cpu"),
        ("image.precision", "f32"),
        ("image.vae-tile", "64"),
        ("image.vae-tile-overlap", "8"),
    ];
    let settings = jllm_base::Settings::defaults().with(&args).unwrap();
    let hub = jllm_model::hub::HuggingFaceHub::with(Some("http://127.0.0.1:1"), None, 5000).unwrap();
    let pipe = jllm_media::diffusion::image_models::load(&settings, &hub, &dir_s).unwrap();
    let img = Arc::new(ImageHttp::new(Arc::new(MediaImagePipeline::new(pipe)), "tiny-sd"));
    let srv = Server::new(|s| {
        s.with_images(img);
    });
    let port = srv.inner.port();
    let r = http(port, "GET", "/v1/models", None, b"");
    assert_eq!(r.status, 200);
    let j = json::parse(&r.text()).unwrap();
    let mo = &j.get("data").unwrap().as_array().unwrap()[0];
    assert_eq!(mo.get("id").and_then(|v| v.as_str()), Some("tiny-sd"));
    assert_eq!(mo.get("kind").and_then(|v| v.as_str()), Some("image"));
    assert!(mo.get("description").and_then(|v| v.as_str()).is_some_and(|d| d.contains("StableDiffusionPipeline")), "{}", r.text());

    let req = r#"{"prompt":"a cat","size":"64x64","n":1,"steps":1,"guidance":0,"seed":7,"scheduler":"euler","response_format":"url"}"#;
    let r = http(port, "POST", "/v1/images/generations", Some("application/json"), req.as_bytes());
    assert_eq!(r.status, 200, "{}", r.text());
    let j = json::parse(&r.text()).unwrap();
    let item = &j.get("data").unwrap().as_array().unwrap()[0];
    assert_eq!(item.get("width").and_then(|v| v.as_i64()), Some(64));
    assert_eq!(item.get("height").and_then(|v| v.as_i64()), Some(64));
    assert_eq!(item.get("seed").and_then(|v| v.as_i64()), Some(7));
    let url = item.get("url").and_then(|v| v.as_str()).unwrap().to_string();
    assert!(url.starts_with("http://localhost/v1/images/files/") && url.ends_with(".png"), "{url}");
    let r = http(port, "GET", url.trim_start_matches("http://localhost"), None, b"");
    assert_eq!((r.status, r.header("content-type")), (200, "image/png"));
    let decoded = jllm_media::diffusion::imaging::decode(&r.body).unwrap();
    assert_eq!((decoded.width, decoded.height), (64, 64));
    assert!(j.get("timing").and_then(|v| v.get("unet_s")).and_then(|v| v.as_f64()).is_some_and(|v| v >= 0.0));
}

// ------------------------------------------------------------------ VideoHttp

struct FakeVideo {
    seen: Mutex<Vec<VideoRequest>>,
    w: u32,
    h: u32,
}
impl VideoPipeline for FakeVideo {
    fn description(&self) -> String {
        "fake video".into()
    }
    fn defaults(&self) -> VideoDefaults {
        VideoDefaults { frames: 4, fps: 8.0, steps: 4, guidance: 0.0, size: 64, scheduler: "ddim".into() }
    }
    fn max_frames(&self) -> i32 {
        16
    }
    fn size_multiple(&self) -> i32 {
        32
    }
    fn generate(&self, req: &VideoRequest, listener: &mut dyn VideoProgress) -> Result<GeneratedClip, PipelineError> {
        self.seen.lock().unwrap().push(req.clone());
        for step in 1..=req.steps {
            listener.progress(step, req.steps, None);
        }
        for f in 0..req.frames {
            listener.decoded(f, req.frames);
        }
        let rgb = vec![128u8; (self.w * self.h * 3) as usize];
        let frames = (0..req.frames)
            .map(|_| ImageFrame { width: self.w, height: self.h, rgb: rgb.clone(), png: Some(vec![1, 2, 3]), jpeg: Some(vec![4, 5]) })
            .collect();
        Ok(GeneratedClip { frames, timings: VideoTimings { text_s: 0.1, unet_s: 0.2, vae_s: 0.3 } })
    }
}

struct FakeEncoder;
impl VideoEncoder for FakeEncoder {
    fn encode(&self, frames: &[ImageFrame], _fps: f64, format: VideoFormat, _ffmpeg: Option<&str>) -> Result<Vec<u8>, PipelineError> {
        Ok(format!("FAKE-{}-{}", format.ext(), frames.len()).into_bytes())
    }
}

#[test]
fn video_http_protocol_and_validation() {
    let cfg = VideoConfig { ffmpeg: Some("/usr/bin/ffmpeg".into()), default_format: "auto".into() };
    let fake = Arc::new(FakeVideo { seen: Mutex::new(Vec::new()), w: 64, h: 64 });
    let vid = Arc::new(VideoHttp::with_encoder(fake.clone(), Arc::new(FakeEncoder), "vid-model", cfg.clone()));
    let srv = Server::new(|s| {
        s.with_video(vid.clone());
    });
    let port = srv.inner.port();
    let r = http(port, "GET", "/v1/models", None, b"");
    let j = json::parse(&r.text()).unwrap();
    let mo = &j.get("data").unwrap().as_array().unwrap()[0];
    assert_eq!(
        json::write(mo),
        "{\"id\":\"vid-model\",\"object\":\"model\",\"owned_by\":\"jllm-serve\",\"kind\":\"video\",\"description\":\"fake video\",\"defaults\":{\"steps\":4,\"guidance\":0.0,\"size\":64,\"frames\":4,\"fps\":8.0,\"scheduler\":\"ddim\",\"max_frames\":16},\"size_multiple\":32,\"formats\":[\"mp4\",\"webp\",\"gif\"]}"
    );
    // generation with default output format -> mp4 (ffmpeg available)
    let req = "{\"prompt\":\"a balloon\",\"size\":\"64x64\",\"num_frames\":2,\"fps\":4,\"steps\":2,\"guidance\":0,\"seed\":3,\"include_frames\":\"png\"}";
    let r = http(port, "POST", "/v1/videos/generations", Some("application/json"), req.as_bytes());
    assert_eq!(r.status, 200, "{}", r.text());
    let j = json::parse(&r.text()).unwrap();
    let data = j.get("data").unwrap().as_array().unwrap();
    assert_eq!(data.len(), 1);
    let item = &data[0];
    assert_eq!(item.get("format").and_then(|v| v.as_str()), Some("mp4"));
    assert_eq!(item.get("mime_type").and_then(|v| v.as_str()), Some("video/mp4"));
    assert_eq!(item.get("width").and_then(|v| v.as_i64()), Some(64));
    assert_eq!(item.get("frames").and_then(|v| v.as_i64()), Some(2));
    assert_eq!(item.get("fps").and_then(|v| v.as_f64()), Some(4.0));
    assert_eq!(item.get("duration").and_then(|v| v.as_f64()), Some(0.5));
    assert_eq!(item.get("seed").and_then(|v| v.as_i64()), Some(3));
    assert_eq!(item.get("revised_prompt").and_then(|v| v.as_str()), Some("a balloon"));
    assert_eq!(item.get("frame_images").unwrap().as_array().unwrap().len(), 2);
    assert_eq!(
        json::write(j.get("usage").unwrap()),
        "{\"videos\":1,\"frames\":2,\"steps\":2}"
    );
    assert!(r.text().contains("\"bytes\":10"));
    // url + files route
    let req = "{\"prompt\":\"clip\",\"size\":\"64x64\",\"frames\":1,\"output_format\":\"gif\",\"response_format\":\"url\",\"seed\":1}";
    let r = http(port, "POST", "/v1/videos/generations", Some("application/json"), req.as_bytes());
    assert_eq!(r.status, 200, "{}", r.text());
    let j = json::parse(&r.text()).unwrap();
    let url = j.get("data").unwrap().as_array().unwrap()[0].get("url").and_then(|v| v.as_str()).unwrap().to_string();
    assert!(url.starts_with("http://localhost/v1/videos/files/") && url.ends_with(".gif"), "{url}");
    let r = http(port, "GET", url.trim_start_matches("http://localhost"), None, b"");
    assert_eq!((r.status, r.header("content-type")), (200, "image/gif"));
    assert_eq!(r.body, b"FAKE-gif-1");
    let r = http(port, "GET", "/v1/videos/files/nope.webp", None, b"");
    assert_eq!(r.status, 404);
    assert_eq!(r.text(), "{\"error\":{\"message\":\"no such video (it may have been evicted)\",\"type\":\"not_found\"}}");
    // streaming
    let req = "{\"prompt\":\"clip\",\"size\":\"64x64\",\"frames\":1,\"steps\":1,\"output_format\":\"webp\",\"stream\":true,\"seed\":1}";
    let r = http(port, "POST", "/v1/videos/generations", Some("application/json"), req.as_bytes());
    assert_eq!(r.status, 200);
    let t = r.text();
    assert!(t.contains("\"type\":\"video_generation.progress\",\"video\":0,\"step\":1,\"steps\":1"));
    assert!(t.contains("\"type\":\"video_generation.decoding\",\"video\":0,\"frame\":0,\"frames\":1"));
    assert!(t.contains("\"type\":\"video_generation.completed\",\"video\":0"));
    assert!(t.contains("\"type\":\"video_generation.done\""));
    assert!(t.ends_with("data: [DONE]\n\n"));
    // /v1/videos/encode with two tiny PNG frames
    let Some(png) = tiny_png() else { return };
    let b64 = {
        use base64::Engine;
        base64::engine::general_purpose::STANDARD.encode(&png)
    };
    let req = format!("{{\"frames\":[\"{b64}\",\"{b64}\"],\"fps\":4,\"output_format\":\"webp\",\"response_format\":\"b64_json\"}}");
    let r = http(port, "POST", "/v1/videos/encode", Some("application/json"), req.as_bytes());
    assert_eq!(r.status, 200, "{}", r.text());
    let j = json::parse(&r.text()).unwrap();
    let item = &j.get("data").unwrap().as_array().unwrap()[0];
    assert_eq!(item.get("format").and_then(|v| v.as_str()), Some("webp"));
    assert_eq!(item.get("mime_type").and_then(|v| v.as_str()), Some("image/webp"));
    assert_eq!(item.get("width").and_then(|v| v.as_i64()), Some(4));
    assert_eq!(item.get("height").and_then(|v| v.as_i64()), Some(4));
    assert_eq!(item.get("frames").and_then(|v| v.as_i64()), Some(2));
    // validation
    let bad: &[(&str, &str, &str)] = &[
        ("/v1/videos/generations", "{\"prompt\":\"\"}", "prompt is required"),
        ("/v1/videos/generations", "{\"prompt\":\"x\",\"n\":5}", "n must be 1 to 4"),
        ("/v1/videos/generations", "{\"prompt\":\"x\",\"response_format\":\"png\"}", "response_format must be b64_json or url"),
        ("/v1/videos/generations", "{\"prompt\":\"x\",\"size\":\"abc\"}", "size must look like 512x512"),
        ("/v1/videos/generations", "{\"prompt\":\"x\",\"size\":\"65x64\"}", "size must be a multiple of 32 on both sides for this model, got 65x64"),
        ("/v1/videos/generations", "{\"prompt\":\"x\",\"frames\":17}", "num_frames must be 1 to 16 for this model"),
        ("/v1/videos/generations", "{\"prompt\":\"x\",\"fps\":0}", "fps must be above 0 and at most 60"),
        ("/v1/videos/generations", "{\"prompt\":\"x\",\"output_format\":\"avi\"}", "unknown video format 'avi'"),
        ("/v1/videos/generations", "{\"prompt\":\"x\",\"steps\":0}", "steps must be 1..200"),
        ("/v1/videos/generations", "{\"prompt\":\"x\",\"guidance\":51}", "guidance must be 0..50"),
        ("/v1/videos/generations", "{\"prompt\":\"x\",\"size\":\"1024x1056\"}", "clips larger than 1024x1024 pixels are not supported"),
        ("/v1/videos/generations", "{\"prompt\":\"x\",\"include_frames\":\"bmp\"}", "include_frames must be png, jpeg or false"),
        ("/v1/videos/encode", "{}", "frames must be a non-empty list of base64 pictures"),
        ("/v1/videos/encode", "{\"frames\":[\"\"]}", "frames contains an empty entry"),
        ("/v1/videos/encode", "{\"frames\":[\"aGk=\"],\"fps\":0}", "fps must be above 0 and at most 60"),
    ];
    for (path, req, needle) in bad {
        let r = http(port, "POST", path, Some("application/json"), req.as_bytes());
        assert_eq!(r.status, 400, "{path} {req}: {}", r.text());
        assert!(r.text().contains(needle), "{path} {req}: expected {needle} in {}", r.text());
    }
    // no ffmpeg: mp4 refused, default format webp
    let cfg_no = VideoConfig { ffmpeg: None, default_format: "auto".into() };
    let vid2 = Arc::new(VideoHttp::with_encoder(fake.clone(), Arc::new(FakeEncoder), "vid2", cfg_no));
    let srv2 = Server::new(|s| {
        s.with_video(vid2);
    });
    let r = http(srv2.inner.port(), "POST", "/v1/videos/generations", Some("application/json"), b"{\"prompt\":\"x\",\"size\":\"64x64\",\"output_format\":\"mp4\"}");
    assert_eq!(r.status, 400);
    assert!(r.text().contains("mp4 output needs ffmpeg"));
    let r = http(srv2.inner.port(), "POST", "/v1/videos/generations", Some("application/json"), b"{\"prompt\":\"x\",\"size\":\"64x64\",\"slash\":1}");
    assert_eq!(r.status, 200, "{}", r.text());
    assert!(r.text().contains("\"format\":\"webp\""));
    // unavailable D6 boundaries
    let vid_u = Arc::new(VideoHttp::new(
        Arc::new(UnavailableVideoPipeline {
            description: "unported".into(),
            defaults: VideoDefaults { frames: 16, fps: 8.0, steps: 25, guidance: 7.5, size: 512, scheduler: "ddim".into() },
            max_frames: 32,
            size_multiple: 64,
        }),
        "vid",
        VideoConfig { ffmpeg: None, default_format: "webp".into() },
    ));
    let srv3 = Server::new(|s| {
        s.with_video(vid_u);
    });
    let r = http(srv3.inner.port(), "POST", "/v1/videos/generations", Some("application/json"), b"{\"prompt\":\"x\",\"size\":\"64x64\"}");
    assert_eq!(r.status, 500);
    assert!(r.text().contains("WP D6"), "{}", r.text());
    let r = http(srv3.inner.port(), "POST", "/v1/videos/encode", Some("application/json"), format!("{{\"frames\":[\"{b64}\"]}}").as_bytes());
    assert_eq!(r.status, 500);
    assert!(r.text().contains("WP D6"), "{}", r.text());
}

#[test]
fn video_http_generates_through_the_real_tiny_animatediff_pipeline() {
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/media/diffusion/repo");
    let base = repo.join("tiny-sd");
    let adapter = repo.join("tiny-motion-adapter");
    if !base.join("unet/diffusion_pytorch_model.safetensors").is_file()
        || !adapter.join("diffusion_pytorch_model.safetensors").is_file()
    {
        eprintln!("SKIPPED: tiny-sd/tiny-motion-adapter fixtures are absent");
        return;
    }
    let base_s = base.to_str().unwrap().to_string();
    let args: Vec<(&str, &str)> = vec![
        ("video.backend", "cpu"),
        ("video.precision", "f32"),
        ("video.base-model", &base_s),
        ("video.decode-chunk", "1"),
        ("image.vae-tile", "64"),
        ("image.vae-tile-overlap", "8"),
    ];
    let settings = jllm_base::Settings::defaults().with(&args).unwrap();
    let hub = jllm_model::hub::HuggingFaceHub::with(Some("http://127.0.0.1:1"), None, 5000).unwrap();
    let pipe = MediaVideoPipeline::from_settings(&settings, &hub, adapter.to_str().unwrap()).unwrap();
    let cfg = VideoConfig { ffmpeg: None, default_format: "gif".into() };
    let vid = Arc::new(VideoHttp::with_encoder(
        Arc::new(pipe),
        Arc::new(MediaVideoEncoder),
        "tiny-animatediff",
        cfg,
    ));
    let srv = Server::new(|s| {
        s.with_video(vid);
    });
    let port = srv.inner.port();
    let req = r#"{"prompt":"a cat","size":"64x64","num_frames":1,"fps":8,"steps":1,"guidance":0,"seed":7,"scheduler":"ddim","output_format":"gif","response_format":"b64_json","include_frames":"png"}"#;
    let r = http(port, "POST", "/v1/videos/generations", Some("application/json"), req.as_bytes());
    assert_eq!(r.status, 200, "{}", r.text());
    let j = json::parse(&r.text()).unwrap();
    let item = &j.get("data").unwrap().as_array().unwrap()[0];
    assert_eq!(item.get("format").and_then(|v| v.as_str()), Some("gif"));
    assert_eq!(item.get("mime_type").and_then(|v| v.as_str()), Some("image/gif"));
    assert_eq!(item.get("width").and_then(|v| v.as_i64()), Some(64));
    assert_eq!(item.get("height").and_then(|v| v.as_i64()), Some(64));
    assert_eq!(item.get("frames").and_then(|v| v.as_i64()), Some(1));
    assert_eq!(item.get("frame_images").unwrap().as_array().unwrap().len(), 1);
    assert_eq!(
        json::write(j.get("usage").unwrap()),
        "{\"videos\":1,\"frames\":1,\"steps\":1}"
    );
    use base64::Engine;
    let gif = base64::engine::general_purpose::STANDARD
        .decode(item.get("b64_json").and_then(|v| v.as_str()).unwrap())
        .unwrap();
    assert_eq!(&gif[..6], b"GIF89a");
}

// ------------------------------------------------------------------ AudioRoutes

/// A fake speech model: a tone whose length is 50 ms per character (`AudioTest.Tone`).
struct Tone;
impl SpeechModel for Tone {
    fn sample_rate(&self) -> i32 {
        24000
    }
    fn voices(&self) -> Vec<String> {
        vec!["a".into(), "b".into()]
    }
    fn describe(&self) -> String {
        "tone".into()
    }
    fn synthesize(
        &self,
        text: &str,
        voice: Option<&str>,
        _o: &SpeechOptions,
        _hooks: &mut dyn SpeechHooks,
    ) -> jllm_base::Result<Vec<f32>> {
        let len = text.encode_utf16().count() * 1200;
        let hz = if voice.is_none() { 300.0 } else { 500.0 };
        Ok((0..len)
            .map(|i| (0.3 * (2.0 * std::f64::consts::PI * hz * i as f64 / 24000.0).sin()) as f32)
            .collect())
    }
}

#[test]
fn audio_routes_speech_and_models() {
    let models = Arc::new(AudioModels::new());
    models.add_tts("tone", "test", "tone", Arc::new(Tone)).unwrap();
    let routes = Arc::new(AudioRoutes::new(
        models.clone(),
        AudioDecoder::new("off", 600.0),
        AudioSettings { tts_max_chars: 40, ..AudioSettings::default() },
    ));
    let srv = Server::new(|s| {
        s.set_audio(routes.clone());
    });
    let port = srv.inner.port();
    let r = http(port, "GET", "/api/audio/models", None, b"");
    assert_eq!(r.status, 200);
    let j = json::parse(&r.text()).unwrap();
    let a = j.as_array().unwrap();
    assert_eq!(a.len(), 1);
    assert_eq!(
        json::write(&a[0]),
        "{\"id\":\"tone\",\"kind\":\"text-to-speech\",\"source\":\"test\",\"backend\":\"tone\",\"description\":\"tone\",\"voices\":[\"a\",\"b\"],\"sampleRate\":24000}"
    );
    let r = http(port, "GET", "/v1/models", None, b"");
    let j = json::parse(&r.text()).unwrap();
    let data = j.get("data").unwrap().as_array().unwrap();
    assert_eq!(data.len(), 1);
    assert_eq!(data[0].get("kind").and_then(|v| v.as_str()), Some("text-to-speech"));
    assert_eq!(data[0].get("owned_by").and_then(|v| v.as_str()), Some("jllm-serve"));
    assert!(data[0].get("created").is_some());

    // speech: wav of the model's audio
    let r = http(port, "POST", "/v1/audio/speech", Some("application/json"), b"{\"input\":\"hello\",\"voice\":\"a\"}");
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.header("content-type"), "audio/wav");
    let a = wav::read(&r.body).unwrap();
    assert_eq!(a.length(), 6000, "speech: wav of the model's audio");
    // raw 16-bit pcm, rate replaced by the model's sample rate
    let r = http(port, "POST", "/v1/audio/speech", Some("application/json"), b"{\"input\":\"hello\",\"response_format\":\"pcm\"}");
    assert_eq!(r.status, 200);
    assert_eq!(r.body.len(), 12000, "speech: raw 16-bit pcm");
    assert_eq!(r.header("content-type"), "audio/L16; rate=24000; channels=1");
    // speed != 1 runs the real A4 WSOLA time stretch (Java AudioTest.api: halves the length)
    let r = http(port, "POST", "/v1/audio/speech", Some("application/json"), b"{\"input\":\"hello\",\"speed\":2}");
    assert_eq!(r.status, 200, "{}", r.text());
    let n = wav::read(&r.body).unwrap().length();
    assert!((n as isize - 3000).abs() < 5, "speed 2 halves the length: {n}");
    // validation 400s
    for bad in [
        "{}",
        "{\"input\":\"x\",\"voice\":\"zz\"}",
        "{\"input\":\"x\",\"speed\":9}",
        "{\"input\":\"x\",\"response_format\":\"ogg\"}",
        &format!("{{\"input\":\"{}\"}}", "x".repeat(50)),
    ] {
        let r = http(port, "POST", "/v1/audio/speech", Some("application/json"), bad.as_bytes());
        assert_eq!(r.status, 400, "{bad}: {}", r.text());
        assert!(r.text().contains("\"error\""), "{bad}");
        assert!(r.text().contains("\"param\":null"), "{bad}");
    }
    // mp3 needs ffmpeg: with "off" it is a 400
    let r = http(port, "POST", "/v1/audio/speech", Some("application/json"), b"{\"input\":\"hello\",\"response_format\":\"mp3\"}");
    assert_eq!(r.status, 400);
    // syntax checks
    assert!(encoder::FORMATS.contains(&"wav"));
    assert_eq!(encoder::content_type("flac"), "audio/flac");
    // 405
    let r = http(port, "GET", "/v1/audio/speech", None, b"");
    assert_eq!(r.status, 405);
    let r = http(port, "GET", "/v1/audio/transcriptions", None, b"");
    assert_eq!(r.status, 405);
    // no model of the kind -> 404 model_not_found
    let r = http(port, "POST", "/v1/audio/transcriptions", Some("multipart/form-data; boundary=x"), b"--x--\r\n");
    assert_eq!(r.status, 404);
    assert!(r.text().contains("\"code\":\"model_not_found\""), "{}", r.text());
    assert!(r.text().contains("no speech-to-text model is loaded"));
    // two TTS models loaded: an unknown or absent name is a Java 404 naming the loaded models
    let m2 = Arc::new(AudioModels::new());
    m2.add_tts("a", "test", "tone", Arc::new(Tone)).unwrap();
    m2.add_tts("tone", "test", "tone", Arc::new(Tone)).unwrap();
    let r2 = Arc::new(AudioRoutes::new(m2, AudioDecoder::new("off", 600.0), AudioSettings { tts_max_chars: 40, ..AudioSettings::default() }));
    let srv3 = Server::new(|s| s.set_audio(r2));
    let r = http(srv3.inner.port(), "POST", "/v1/audio/speech", Some("application/json"), b"{\"input\":\"hi\",\"model\":\"nope\"}");
    assert_eq!(r.status, 404);
    assert!(r.text().contains("not a loaded text-to-speech model"));
    let r = http(srv3.inner.port(), "POST", "/v1/audio/speech", Some("application/json"), b"{\"input\":\"hi\"}");
    assert_eq!(r.status, 404);
    assert!(r.text().contains("model 'null' is not a loaded text-to-speech model; loaded: a, tone"));
}

#[test]
fn audio_transcription_protocol_with_fake_stt() {
    struct FakeStt {
        cancel: AtomicI32,
    }
    impl SpeechToText for FakeStt {
        fn backend(&self) -> String {
            "fake".into()
        }
        fn description(&self) -> String {
            "Whisper fake".into()
        }
        fn transcribe(&self, audio: &[f32], o: &TranscribeOptions, hooks: &mut dyn TranscribeHooks) -> jllm_base::Result<Transcript> {
            if o.translate {
                return Err(Error::invalid("fake cannot translate"));
            }
            let words = o.word_timestamps;
            let seg = Segment {
                id: 0,
                seek: 0,
                start: 0.5,
                end: 1.0,
                text: " hi".into(),
                tokens: vec![1, 2],
                temperature: 0.0,
                avg_logprob: -0.1,
                compression_ratio: 1.0,
                no_speech_prob: 0.0,
                words: if words { vec![jllm_media::audio::Word { word: "hi".into(), start: 0.5, end: 1.0 }] } else { vec![] },
            };
            hooks.progress(0.5);
            hooks.segment(&seg);
            if self.cancel.load(Ordering::SeqCst) > 0 {
                return Err(Error::other(jllm_media::audio::whisper_transcriber::Cancelled));
            }
            Ok(Transcript {
                language: "en".into(),
                task: if o.translate { "translate" } else { "transcribe" }.into(),
                duration: audio.len() as f64 / 16000.0,
                text: " hi".into(),
                segments: vec![seg],
                language_probs: vec![],
            })
        }
    }
    let models = Arc::new(AudioModels::new());
    models
        .add(
            AudioEntry {
                id: "fake".into(),
                kind: AudioKind::SpeechToText,
                source: "test".into(),
                backend: "fake".into(),
                loaded_at: 1_700_000_000_000,
                load_seconds: 0.0,
                description: "Whisper fake".into(),
                stt: Some(Arc::new(FakeStt { cancel: AtomicI32::new(0) })),
                tts: None,
            },
        )
        .unwrap();
    let routes = Arc::new(AudioRoutes::new(
        models,
        AudioDecoder::new("off", 600.0),
        AudioSettings { stt_fallback: false, stt_condition_on_previous: false, tts_max_chars: 40 },
    ));
    let srv = Server::new(|s| s.set_audio(routes));
    let port = srv.inner.port();
    let Some(wav_bytes) = require("tiny.wav") else { return };
    let b = "----a";
    let body = multipart_body(b, &[("file", Some("a.wav"), Some("audio/wav"), &wav_bytes), ("model", None, None, b"fake")]);
    let ct = format!("multipart/form-data; boundary={b}");
    let r = http(port, "POST", "/v1/audio/transcriptions", Some(&ct), &body);
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.header("content-type"), "application/json");
    assert_eq!(r.text(), "{\"text\":\" hi\"}");
    // text format
    let body = multipart_body(b, &[("file", Some("a.wav"), Some("audio/wav"), &wav_bytes), ("response_format", None, None, b"text")]);
    let r = http(port, "POST", "/v1/audio/transcriptions", Some(&ct), &body);
    assert_eq!((r.status, r.header("content-type")), (200, "text/plain; charset=utf-8"));
    assert_eq!(r.text(), " hi\n");
    // verbose_json with word granularities
    let body = multipart_body(b, &[("file", Some("a.wav"), Some("audio/wav"), &wav_bytes), ("response_format", None, None, b"verbose_json"), ("timestamp_granularities[]", None, None, b"word")]);
    let r = http(port, "POST", "/v1/audio/transcriptions", Some(&ct), &body);
    assert_eq!(r.status, 200);
    let j = json::parse(&r.text()).unwrap();
    assert_eq!(j.get("task").and_then(|v| v.as_str()), Some("transcribe"));
    assert!(j.get("words").is_some(), "timestamp_granularities[]=word adds words");
    assert!(j.get("segments").is_some());
    // srt / vtt
    for fmt in ["srt", "vtt"] {
        let body = multipart_body(b, &[("file", Some("a.wav"), Some("audio/wav"), &wav_bytes), ("response_format", None, None, fmt.as_bytes())]);
        let r = http(port, "POST", "/v1/audio/transcriptions", Some(&ct), &body);
        assert_eq!(r.status, 200);
        assert!(r.header("content-type").starts_with("text/plain"));
        if fmt == "vtt" {
            assert!(r.text().starts_with("WEBVTT"));
        } else {
            assert!(r.text().starts_with("1\n"));
        }
    }
    // translations rejects when the model says so
    let body = multipart_body(b, &[("file", Some("a.wav"), Some("audio/wav"), &wav_bytes)]);
    let r = http(port, "POST", "/v1/audio/translations", Some(&ct), &body);
    assert_eq!(r.status, 400);
    assert!(r.text().contains("fake cannot translate"));
    // streaming events + [DONE]
    let body = multipart_body(b, &[("file", Some("a.wav"), Some("audio/wav"), &wav_bytes), ("stream", None, None, b"true")]);
    let r = http(port, "POST", "/v1/audio/transcriptions", Some(&ct), &body);
    assert_eq!(r.status, 200);
    let t = r.text();
    assert!(t.contains("\"type\":\"transcript.progress\",\"progress\":0.5"));
    assert!(t.contains("\"type\":\"transcript.text.segment\",\"id\":0,\"start\":0.5,\"end\":1.0,\"text\":\" hi\""));
    assert!(t.contains("\"type\":\"transcript.text.done\""));
    assert!(t.ends_with("data: [DONE]\n\n"));
    // streaming validation error is still a plain 400 (nothing streamed)
    let body = multipart_body(b, &[("stream", None, None, b"true")]);
    let r = http(port, "POST", "/v1/audio/transcriptions", Some(&ct), &body);
    assert_eq!(r.status, 400);
    assert!(r.text().contains("the 'file' field is required"));
    // more validation
    let body = multipart_body(b, &[("file", Some("a"), Some("audio/wav"), b"x"), ("response_format", None, None, b"yaml")]);
    let r = http(port, "POST", "/v1/audio/transcriptions", Some(&ct), &body);
    assert_eq!(r.status, 400);
    assert!(r.text().contains("response_format must be one of"));
    let body = multipart_body(b, &[("file", Some("a"), Some("audio/wav"), b"x"), ("temperature", None, None, b"3")]);
    let r = http(port, "POST", "/v1/audio/transcriptions", Some(&ct), &body);
    assert_eq!(r.status, 400);
    assert!(r.text().contains("temperature must be between 0 and 1"));
    let body = multipart_body(b, &[("file", Some("a"), Some("audio/wav"), b"not audio")]);
    let r = http(port, "POST", "/v1/audio/transcriptions", Some(&ct), &body);
    assert_eq!(r.status, 400);
    assert!(r.text().contains("cannot read the audio"));
    let r = http(port, "POST", "/v1/audio/transcriptions", Some("application/json"), b"{}");
    assert_eq!(r.status, 400);
    assert!(r.text().contains("Content-Type must be multipart/form-data"));
}

#[test]
fn audio_whisper_wiring_with_tiny_checkpoint() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../src/test/resources/audio/tiny-whisper");
    if !dir.join("model.safetensors").is_file() {
        eprintln!("SKIPPED: tiny-whisper checkpoint not present");
        return;
    }
    let Some(wav_bytes) = require("tiny.wav") else { return };
    let models = Arc::new(AudioModels::new());
    models.load_whisper("whisper-tiny", "src", &dir, 2).unwrap();
    let routes = Arc::new(AudioRoutes::new(
        models,
        AudioDecoder::new("off", 600.0),
        AudioSettings { stt_fallback: false, stt_condition_on_previous: false, tts_max_chars: 40 },
    ));
    let srv = Server::new(|s| s.set_audio(routes));
    let b = "----w";
    let body = multipart_body(b, &[("file", Some("a.wav"), Some("audio/wav"), &wav_bytes), ("model", None, None, b"whisper-tiny")]);
    let ct = format!("multipart/form-data; boundary={b}");
    let r = http(srv.inner.port(), "POST", "/v1/audio/transcriptions", Some(&ct), &body);
    assert_eq!(r.status, 200, "{}", r.text());
    let j = json::parse(&r.text()).unwrap();
    assert!(j.get("text").and_then(|v| v.as_str()).is_some(), "transcriptions: json by default");
    let body = multipart_body(b, &[("file", Some("a.wav"), Some("audio/wav"), &wav_bytes), ("model", None, None, b"whisper-tiny"), ("response_format", None, None, b"verbose_json"), ("timestamp_granularities[]", None, None, b"word")]);
    let r = http(srv.inner.port(), "POST", "/v1/audio/transcriptions", Some(&ct), &body);
    assert_eq!(r.status, 200, "{}", r.text());
    let j = json::parse(&r.text()).unwrap();
    assert!(j.get("segments").is_some() && j.get("task").and_then(|v| v.as_str()) == Some("transcribe"));
    // language klingon rejected; English-only model cannot translate
    let body = multipart_body(b, &[("file", Some("a.wav"), Some("audio/wav"), &wav_bytes), ("model", None, None, b"whisper-tiny"), ("language", None, None, b"klingon")]);
    let r = http(srv.inner.port(), "POST", "/v1/audio/transcriptions", Some(&ct), &body);
    assert_eq!(r.status, 400, "{}", r.text());
    let body = multipart_body(b, &[("file", Some("a.wav"), Some("audio/wav"), &wav_bytes), ("model", None, None, b"whisper-tiny")]);
    let r = http(srv.inner.port(), "POST", "/v1/audio/translations", Some(&ct), &body);
    assert_eq!(r.status, 400, "{}", r.text());
}

#[test]
fn whisper_backend_selection_metal_auto_cpu() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../src/test/resources/audio/tiny-whisper");
    if !dir.join("model.safetensors").is_file() {
        eprintln!("SKIPPED: tiny-whisper checkpoint not present");
        return;
    }
    let cpu = ServerWhisperModel::load_with(&dir, "cpu", 2, 100, "auto").expect("CPU tiny-whisper");
    assert!(cpu.backend().starts_with("cpu"), "cpu backend: {}", cpu.backend());
    let available = jllm_media::audio::metal_loader::metal_available();
    let auto = ServerWhisperModel::load_with(&dir, "auto", 2, 100, "auto").expect("auto always loads");
    if available {
        assert!(auto.backend().starts_with("metal"), "auto picks Metal: {}", auto.backend());
    } else {
        assert!(auto.backend().starts_with("cpu"), "auto falls back to the CPU: {}", auto.backend());
    }
    match ServerWhisperModel::load_with(&dir, "metal", 2, 100, "auto") {
        Ok(m) => {
            assert!(available, "explicit metal without a Metal device must fail");
            assert!(m.backend().starts_with("metal"), "metal backend: {}", m.backend());
        }
        Err(e) => {
            assert!(!available, "explicit metal should succeed when Metal is available: {e}");
            assert_eq!(e.to_string(), "the Metal backend is not available");
        }
    }
    let models = AudioModels::new();
    models.load_whisper_with("tiny-auto", "src", &dir, "auto", 2, 100, "auto").unwrap();
    let e = &models.list()[0];
    assert_eq!(e.kind, AudioKind::SpeechToText);
    if available {
        assert!(e.backend.starts_with("metal"));
    } else {
        assert!(e.backend.starts_with("cpu"));
    }
}

fn server_outetts_fixture() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("JLLM_OUTETTS_DIR") {
        let p = PathBuf::from(p);
        if p.join("config.json").is_file() {
            return Some(p);
        }
    }
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for rel in [
        "models/OuteAI_OuteTTS-0.3-500M",
        "../models/OuteAI_OuteTTS-0.3-500M",
        "../../models/OuteAI_OuteTTS-0.3-500M",
        "../../../models/OuteAI_OuteTTS-0.3-500M",
    ] {
        let p = crate_dir.join(rel);
        if p.join("config.json").is_file() && p.join("tokenizer.json").is_file() {
            return Some(p);
        }
    }
    None
}

#[test]
fn audio_speech_uses_real_outetts_when_the_model_is_present() {
    let Some(dir) = server_outetts_fixture() else {
        eprintln!(
            "SKIPPED: OuteTTS model and WavTokenizer GGUF not present (set JLLM_OUTETTS_DIR or place models/OuteAI_OuteTTS-0.3-500M; the codec is a 130 MB download)"
        );
        return;
    };
    let parent = dir.parent().unwrap();
    let codec = parent
        .join("ggml-org_WavTokenizer")
        .join("WavTokenizer-Large-75-F16.gguf");
    if !codec.is_file() {
        eprintln!(
            "SKIPPED: OuteTTS checkpoint found but the WavTokenizer codec {} is not present",
            codec.display()
        );
        return;
    }
    let s = jllm_base::Settings::load(&[
        "x",
        &format!("--model.dir={}", parent.display()),
        "--backend=cpu",
        "--audio.backend=cpu",
        "--audio.tts.quant=q8",
    ])
    .unwrap();
    let hub = jllm_model::hub::HuggingFaceHub::with(Some("http://127.0.0.1:9"), None, 1000).unwrap();
    let tts = jllm_media::audio::OuteTts::load(&s, &hub, &dir).expect("OuteTTS load");
    let models = Arc::new(AudioModels::new());
    models.add_tts("outetts", "local", &tts.describe(), Arc::new(tts)).unwrap();
    let routes = Arc::new(AudioRoutes::new(
        models,
        AudioDecoder::new("off", 600.0),
        AudioSettings { tts_max_chars: 64, ..AudioSettings::default() },
    ));
    let srv = Server::new(|s| s.set_audio(routes));
    let r = http(
        srv.inner.port(),
        "POST",
        "/v1/audio/speech",
        Some("application/json"),
        b"{\"input\":\"Hello\",\"voice\":\"en_male_1\"}",
    );
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.header("content-type"), "audio/wav");
    assert!(wav::read(&r.body).unwrap().length() > 0, "OuteTTS produced speech");
}

#[test]
fn replay_media_validation_fixture() {
    let Some(text) = require_str(&fixtures().join("replay.json")) else { return };
    let j = json::parse(&text).unwrap();
    let Some(png) = tiny_png() else { return };
    let models = Arc::new(AudioModels::new());
    models.add_tts("tone", "test", "tone", Arc::new(Tone)).unwrap();
    let routes = Arc::new(AudioRoutes::new(
        models,
        AudioDecoder::new("off", 600.0),
        AudioSettings { tts_max_chars: 40, ..AudioSettings::default() },
    ));
    let img = Arc::new(ImageHttp::new(
        Arc::new(FakeImage { seen: Mutex::new(Vec::new()), png }),
        "image-model",
    ));
    let vid = Arc::new(VideoHttp::with_encoder(
        Arc::new(FakeVideo { seen: Mutex::new(Vec::new()), w: 4, h: 4 }),
        Arc::new(FakeEncoder),
        "video-model",
        VideoConfig { ffmpeg: None, default_format: "webp".into() },
    ));
    let srv = Server::new(|s| {
        s.with_images(img);
        s.with_video(vid);
        s.set_audio(routes);
    });
    for case in j.list("cases").unwrap() {
        let method = case.str("method", "POST");
        let path = case.str("path", "");
        let ct = case.get("content_type").and_then(|v| v.as_str());
        let body = case.str("body", "").as_bytes();
        let r = http(srv.inner.port(), method, path, ct, body);
        let want_status = case.num("status", 0);
        assert_eq!(r.status as i64, want_status, "{method} {path} {}: {}", case.str("body", ""), r.text());
        if let Some(needle) = case.get("contains").and_then(|v| v.as_str()) {
            assert!(r.text().contains(needle), "{method} {path}: expected {needle} in {}", r.text());
        }
    }
    // model objects in the fixture, if present
    if let Some(want) = j.get("models") {
        let r = http(srv.inner.port(), "GET", "/v1/models", None, b"");
        let got = json::parse(&r.text()).unwrap();
        let got_data = got.get("data").unwrap();
        let want_text = json::write(want);
        let got_list = got_data.as_array().unwrap();
        // only the entries the fixture lists, in order
        let mut got_vals = Vec::new();
        for w in want.as_array().unwrap() {
            let id = w.get("id").and_then(|v| v.as_str());
            let g = got_list.iter().find(|x| x.get("id").and_then(|v| v.as_str()) == id).unwrap();
            got_vals.push(g.clone());
        }
        assert_eq!(json::write(&Value::Array(got_vals)), want_text);
    }
}
