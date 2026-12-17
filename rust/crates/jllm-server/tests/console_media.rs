//! Console W6 media controller tests: ports of `ImagesApiTest`, `VideosApiTest` and `AudioApiTest` plus the media
//! model-management and tool checks. Tiny committed fixtures (tiny-sd, tiny-motion-adapter) and the small
//! tiny-whisper checkpoint stand in for real models; tests skip with a clear `SKIPPED:` message when absent.

use indexmap::IndexMap;
use jllm_base::{json, Value};
use jllm_media::diffusion::{Devices, ImagePipeline, VideoPipeline};
use jllm_media::vision::image_decoder;
use jllm_server::console::media_tools;
use jllm_server::console::web_properties::WebProperties;
use jllm_server::{ConsoleServer, Options};
use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

const AUTH: &str = "Bearer secret";

struct Resp {
    status: u16,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}
impl Resp {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
    fn json(&self) -> Value {
        json::parse(&self.text()).unwrap_or_else(|e| panic!("not JSON ({e}): {}", self.text()))
    }
    fn header(&self, k: &str) -> &str {
        self.headers.get(k).map(String::as_str).unwrap_or("")
    }
}

struct Server {
    _dir: tempfile::TempDir,
    server: Arc<ConsoleServer>,
    port: u16,
}

impl Drop for Server {
    fn drop(&mut self) {
        self.server.close();
    }
}

fn start(api_key: &str, initial: Option<&str>) -> Server {
    let dir = tempfile::tempdir().unwrap();
    let props = WebProperties {
        settings_file: dir.path().join("jllm-web.properties").display().to_string(),
        tools_file: dir.path().join("jllm-web-tools.json").display().to_string(),
        kv_cache: false,
        kv_cache_dir: dir.path().join("kv-cache").display().to_string(),
        model_dirs: Vec::new(),
        api_key: api_key.to_string(),
        ..WebProperties::defaults()
    };
    if let Some(text) = initial {
        std::fs::write(&props.settings_file, text).unwrap();
    }
    let server = Arc::new(ConsoleServer::new(props, "127.0.0.1", 0, Options::defaults()).unwrap());
    let port = server.port();
    let s2 = server.clone();
    thread::spawn(move || s2.serve());
    Server { _dir: dir, server, port }
}

impl Server {
    fn request_bytes(&self, method: &str, path: &str, body: &[u8], headers: &[(&str, &str)]) -> Resp {
        let mut head = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
        for (k, v) in headers {
            head.push_str(&format!("{k}: {v}\r\n"));
        }
        if !body.is_empty() || method == "POST" || method == "PUT" {
            head.push_str(&format!("Content-Length: {}\r\n", body.len()));
        }
        head.push_str("\r\n");
        let mut raw = head.into_bytes();
        raw.extend_from_slice(body);
        let mut s = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
        s.write_all(&raw).unwrap();
        s.flush().unwrap();
        read_response(&mut s).unwrap()
    }
    fn request(&self, method: &str, path: &str, body: Option<&str>, headers: &[(&str, &str)]) -> Resp {
        self.request_bytes(method, path, body.map(str::as_bytes).unwrap_or(&[]), headers)
    }
    fn get(&self, path: &str) -> Resp {
        self.request("GET", path, None, &[])
    }
    fn get_auth(&self, path: &str) -> Resp {
        self.request("GET", path, None, &[("Authorization", AUTH)])
    }
    fn post_json(&self, path: &str, body: &str) -> Resp {
        self.request("POST", path, Some(body), &[("Content-Type", "application/json"), ("Authorization", AUTH)])
    }
    fn post_json_noauth(&self, path: &str, body: &str) -> Resp {
        self.request("POST", path, Some(body), &[("Content-Type", "application/json")])
    }
    fn post_multipart(&self, path: &str, content_type: &str, body: &[u8], auth: bool) -> Resp {
        if auth {
            self.request_bytes("POST", path, body, &[("Content-Type", content_type), ("Authorization", AUTH)])
        } else {
            self.request_bytes("POST", path, body, &[("Content-Type", content_type)])
        }
    }
}

fn read_line(s: &mut TcpStream) -> io::Result<Option<String>> {
    let mut v = Vec::new();
    let mut b = [0u8; 1];
    loop {
        match s.read(&mut b)? {
            0 => {
                if v.is_empty() {
                    return Ok(None);
                }
                break;
            }
            _ => {
                if b[0] == b'\n' {
                    if v.last() == Some(&b'\r') {
                        v.pop();
                    }
                    break;
                }
                v.push(b[0]);
            }
        }
    }
    Ok(Some(String::from_utf8_lossy(&v).into_owned()))
}

fn read_response(s: &mut TcpStream) -> io::Result<Resp> {
    let status_line = read_line(s)?.ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "closed before status"))?;
    let code: u16 = status_line.split(' ').nth(1).unwrap_or("0").parse().unwrap_or(0);
    let mut headers = HashMap::new();
    while let Some(line) = read_line(s)? {
        if line.is_empty() {
            break;
        }
        if let Some(c) = line.find(':') {
            headers.insert(line[..c].trim().to_lowercase(), line[c + 1..].trim().to_string());
        }
    }
    let mut body = Vec::new();
    if headers.get("transfer-encoding").map(String::as_str) == Some("chunked") {
        loop {
            let size = read_line(s)?.unwrap_or_default();
            let n = usize::from_str_radix(size.trim(), 16).unwrap_or(0);
            if n == 0 {
                let _ = read_line(s)?;
                break;
            }
            let mut chunk = vec![0u8; n];
            s.read_exact(&mut chunk)?;
            body.extend_from_slice(&chunk);
            let _ = read_line(s)?;
        }
    } else if let Some(len) = headers.get("content-length") {
        let n: usize = len.parse().unwrap_or(0);
        body.resize(n, 0);
        if n > 0 {
            s.read_exact(&mut body)?;
        }
    }
    Ok(Resp { status: code, headers, body })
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

fn b64(data: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(data)
}
fn unb64(s: &str) -> Vec<u8> {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.decode(s).unwrap()
}

fn fixture(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures").join(rel)
}

fn whisper_fixture() -> Option<PathBuf> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../src/test/resources/audio/tiny-whisper");
    if !dir.join("model.safetensors").is_file() || !dir.join("tokenizer.json").is_file() {
        eprintln!("SKIPPED: tiny-whisper checkpoint not present at {}", dir.display());
        return None;
    }
    Some(dir)
}

fn args(pairs: &[(&str, Value)]) -> IndexMap<String, Value> {
    pairs.iter().map(|(k, v)| ((*k).to_string(), v.clone())).collect()
}

// ------------------------------------------------------------------ images

#[test]
fn images_api_edits_streaming_models_and_tools() {
    let tiny_sd = fixture("media/diffusion/repo/tiny-sd");
    if !tiny_sd.join("unet/diffusion_pytorch_model.safetensors").is_file() {
        eprintln!("SKIPPED: tiny-sd fixture not present at {}", tiny_sd.display());
        return;
    }
    let srv = start("secret", None);
    // no model loaded
    let r = srv.post_json("/v1/images/generations", "{\"prompt\":\"a cat\"}");
    assert_eq!(r.status, 404);
    assert_eq!(r.json().get("error").unwrap().str("code", ""), "model_not_found");

    let pipeline = ImagePipeline::new(&tiny_sd, Devices::cpu(), None).expect("tiny-sd pipeline");
    srv.server.images().register("tiny-sd", "test/tiny-sd", pipeline, Default::default(), 0.0);

    // generation in b64, deterministic with a seed
    let body = "{\"model\":\"tiny-sd\",\"prompt\":\"a cat on a sofa\",\"n\":2,\"size\":\"64x64\",\"steps\":2,\"guidance\":4,\"seed\":5,\"scheduler\":\"euler_a\"}";
    let r = srv.post_json("/v1/images/generations", body);
    assert_eq!(r.status, 200, "{}", r.text());
    let out = r.json();
    let data = out.get("data").unwrap().as_array().unwrap();
    assert_eq!(data.len(), 2);
    assert_eq!(data[0].num("seed", 0), 5);
    assert_eq!(data[1].num("seed", 0), 6);
    assert_eq!(data[0].num("width", 0), 64);
    let png = unb64(data[0].str("b64_json", ""));
    assert_eq!(image_decoder::decode(&png).unwrap().width, 64);
    let again = srv.post_json(
        "/v1/images/generations",
        "{\"prompt\":\"a cat on a sofa\",\"n\":1,\"size\":\"64x64\",\"steps\":2,\"guidance\":4,\"seed\":5,\"scheduler\":\"euler_a\"}",
    );
    assert_eq!(again.status, 200, "{}", again.text());
    assert_eq!(
        data[0].str("b64_json", ""),
        again.json().get("data").unwrap().as_array().unwrap()[0].str("b64_json", "")
    );

    // url format and the public files endpoint
    let url = srv.post_json(
        "/v1/images/generations",
        "{\"prompt\":\"a dog\",\"size\":\"64x64\",\"steps\":1,\"response_format\":\"url\",\"seed\":1}",
    );
    assert_eq!(url.status, 200, "{}", url.text());
    let u = url.json().get("data").unwrap().as_array().unwrap()[0].str("url", "").to_string();
    assert!(u.contains("/v1/images/files/") && u.ends_with(".png"), "{u}");
    let path = &u[u.find("/v1/").unwrap()..];
    let file = srv.get(path);
    assert_eq!(file.status, 200);
    assert_eq!(file.header("content-type"), "image/png");
    assert_eq!(image_decoder::decode(&file.body).unwrap().width, 64);
    assert_eq!(srv.get("/v1/images/files/00ff.png").status, 404);

    // streaming events
    let r = srv.post_json(
        "/v1/images/generations",
        "{\"prompt\":\"a cat\",\"size\":\"64x64\",\"steps\":3,\"guidance\":3,\"stream\":true,\"seed\":2}",
    );
    assert_eq!(r.status, 200, "{}", r.text());
    let text = r.text();
    assert!(text.contains("image_generation.progress"), "{text}");
    assert!(text.contains("image_generation.partial_image"), "{text}");
    assert!(text.contains("image_generation.completed"), "{text}");
    assert!(text.trim().ends_with("[DONE]"), "{text}");
    assert!(text.matches("image_generation.progress").count() >= 3);

    // edits: JSON image-to-image and multipart inpainting
    let b = "----W6BOUNDARY".to_string();
    let src = jllm_media::diffusion::imaging::png(&jllm_media::diffusion::imaging::Image {
        width: 64,
        height: 64,
        rgb: vec![0u8; 64 * 64 * 3],
    });
    let r = srv.post_json(
        "/v1/images/edits",
        &json::write(&Value::obj([
            ("prompt", Value::Str("a red house".into())),
            ("image", Value::Str(b64(&src))),
            ("steps", Value::Long(4)),
            ("strength", Value::Double(0.5)),
            ("guidance", Value::Long(3)),
            ("seed", Value::Long(3)),
        ])),
    );
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.json().get("data").unwrap().as_array().unwrap()[0].num("width", 0), 64);
    let mut mask_bytes = vec![0u8; 64 * 64 * 3];
    for y in 16..48 {
        for x in 16..48 {
            let o = (y * 64 + x) * 3;
            mask_bytes[o] = 255;
            mask_bytes[o + 1] = 255;
            mask_bytes[o + 2] = 255;
        }
    }
    let mask = jllm_media::diffusion::imaging::png(&jllm_media::diffusion::imaging::Image {
        width: 64,
        height: 64,
        rgb: mask_bytes,
    });
    let body = multipart_body(
        &b,
        &[
            ("image", Some("image.png"), Some("image/png"), &src),
            ("mask", Some("mask.png"), Some("image/png"), &mask),
            ("prompt", None, None, b"a blue door"),
            ("steps", None, None, b"3"),
            ("seed", None, None, b"4"),
            ("size", None, None, b"64x64"),
            ("guidance", None, None, b"3"),
        ],
    );
    let r = srv.post_multipart("/v1/images/edits", &format!("multipart/form-data; boundary={b}"), &body, true);
    assert_eq!(r.status, 200, "{}", r.text());
    assert!(r.json().get("data").unwrap().as_array().unwrap()[0].get("b64_json").is_some());
    let r = srv.post_json("/v1/images/edits", "{\"prompt\":\"x\"}");
    assert_eq!(r.status, 400);
    assert!(r.text().contains("image is required"), "{}", r.text());
    // oversized text field -> 413
    let big = vec![b'x'; (1 << 20) + 1];
    let body = multipart_body(
        &b,
        &[
            ("image", Some("image.png"), Some("image/png"), &src),
            ("prompt", None, None, &big),
        ],
    );
    let r = srv.post_multipart("/v1/images/edits", &format!("multipart/form-data; boundary={b}"), &body, true);
    assert_eq!(r.status, 413, "{}", r.text());
    assert!(r.text().contains("prompt"), "{}", r.text());

    // validation and access control
    for (body, want) in [
        ("{}", "prompt"),
        ("{\"prompt\":\"x\",\"size\":\"500x500\"}", "multiple of"),
        ("{\"prompt\":\"x\",\"scheduler\":\"nope\"}", "scheduler"),
    ] {
        let r = srv.post_json("/v1/images/generations", body);
        assert_eq!(r.status, 400, "{body}: {}", r.text());
        assert!(r.text().contains(want), "{body}: {}", r.text());
    }
    assert_eq!(srv.post_json("/v1/images/generations", "{\"prompt\":\"x\",\"n\":99}").status, 400);
    assert_eq!(srv.post_json_noauth("/v1/images/generations", "{\"prompt\":\"x\"}").status, 401);
    let r = srv.request("POST", "/v1/images/generations", Some("x"), &[("Content-Type", "text/plain"), ("Authorization", AUTH)]);
    assert_eq!(r.status, 415);

    // models listing and unload
    let v1 = srv.get_auth("/v1/models").json();
    assert!(v1.get("data").unwrap().as_array().unwrap().iter().any(|m| m.str("id", "") == "tiny-sd" && m.str("kind", "") == "image"));
    let loaded = srv.get_auth("/api/models/loaded").json();
    let image = loaded.as_array().unwrap().iter().find(|m| m.str("id", "") == "tiny-sd").unwrap();
    assert_eq!(image.str("kind", ""), "image");
    assert!(image.get("defaults").unwrap().get("steps").is_some());

    // tools
    let tools = media_tools::image_tools(srv.server.images().clone());
    let generator = tools.iter().find(|t| t.name() == "generate_image").unwrap();
    let text = generator
        .call(&args(&[
            ("prompt", Value::Str("a lighthouse".into())),
            ("size", Value::Str("64x64".into())),
            ("steps", Value::Long(2)),
            ("seed", Value::Long(9)),
        ]))
        .expect("generate_image");
    assert!(text.contains("![generated image 1](/v1/images/files/"), "{text}");
    let start = text.find("(/v1/").unwrap() + 1;
    let end = text.find(".png)").unwrap() + 4;
    let link = &text[start..end];
    assert_eq!(srv.get(link).status, 200);
    let edit = tools.iter().find(|t| t.name() == "edit_image").unwrap();
    let out = edit
        .call(&args(&[
            ("image", Value::Str(link.to_string())),
            ("prompt", Value::Str("at night".into())),
            ("steps", Value::Long(4)),
            ("strength", Value::Double(0.6)),
            ("seed", Value::Long(1)),
        ]))
        .expect("edit_image whole");
    assert!(out.contains("/v1/images/files/"), "{out}");
    let region = Value::obj([
        ("x", Value::Double(0.25)),
        ("y", Value::Double(0.25)),
        ("width", Value::Double(0.5)),
        ("height", Value::Double(0.5)),
    ]);
    edit.call(&args(&[
        ("image", Value::Str(link.to_string())),
        ("prompt", Value::Str("a boat".into())),
        ("steps", Value::Long(3)),
        ("region", region),
    ]))
    .expect("edit_image region");
    let missing = edit
        .call(&args(&[
            ("image", Value::Str("/v1/images/files/ffffffffffffffffffffffff.png".into())),
            ("prompt", Value::Str("x".into())),
        ]))
        .unwrap_err();
    assert!(missing.contains("no longer available"), "{missing}");

    // unload through the models endpoint
    let del = srv.request("DELETE", "/api/models/loaded?id=tiny-sd", None, &[("Authorization", AUTH)]);
    assert_eq!(del.status, 200, "{}", del.text());
    assert_eq!(del.text(), "{\"unloaded\":\"tiny-sd\"}");
}

#[test]
fn chat_image_upload_and_describe_tool_validation() {
    let srv = start("", None);
    let png = src_png(8, 8);
    let r = srv.request_bytes("POST", "/api/images", &png, &[("Content-Type", "image/png")]);
    assert_eq!(r.status, 200, "{}", r.text());
    let j = r.json();
    let id = j.str("id", "").to_string();
    assert!(id.starts_with("img-") && id.len() == 16, "{id}");
    assert_eq!(j.num("bytes", 0), png.len() as i64);
    let bad = srv.request_bytes("POST", "/api/images", b"garbage", &[("Content-Type", "image/png")]);
    assert_eq!(bad.status, 400);
    assert!(bad.text().contains("unrecognised image format"), "{}", bad.text());
    let tool = media_tools::describe_image_tool(
        srv.server.models().clone(),
        srv.server.settings().clone(),
        srv.server.chat_images().clone(),
        srv.server.tools_config().clone(),
    );
    assert_eq!(tool.name(), "describe_image");
    let err = tool
        .call(&args(&[("image", Value::Str(id))]))
        .unwrap_err();
    assert!(err.contains("no vision model is loaded"), "{err}");
    let missing = tool.call(&args(&[])).unwrap_err();
    assert!(missing.contains("image"), "{missing}");
}

// ------------------------------------------------------------------ video

#[test]
fn videos_api_encode_streaming_models_and_tool() {
    let tiny_sd = fixture("media/diffusion/repo/tiny-sd");
    let adapter = fixture("media/diffusion/repo/tiny-motion-adapter");
    if !tiny_sd.join("unet/diffusion_pytorch_model.safetensors").is_file() || !adapter.join("config.json").is_file() {
        eprintln!("SKIPPED: tiny-sd or tiny-motion-adapter fixture not present");
        return;
    }
    let srv = start("secret", None);
    let r = srv.post_json("/v1/videos/generations", "{\"prompt\":\"a cat\"}");
    assert_eq!(r.status, 404);
    assert_eq!(r.json().get("error").unwrap().str("code", ""), "model_not_found");

    let pipe = VideoPipeline::new(&tiny_sd, &adapter, Devices::cpu()).expect("tiny video pipeline");
    srv.server.videos().register(
        "tiny-video",
        "test/tiny-motion-adapter",
        "test/tiny-sd",
        pipe,
        Default::default(),
        0.0,
    );

    let r = srv.post_json(
        "/v1/videos/generations",
        &json::write(&Value::obj([
            ("model", Value::Str("tiny-video".into())),
            ("prompt", Value::Str("a balloon over a hill".into())),
            ("n", Value::Long(2)),
            ("size", Value::Str("64x64".into())),
            ("num_frames", Value::Long(4)),
            ("fps", Value::Long(8)),
            ("steps", Value::Long(2)),
            ("guidance", Value::Long(4)),
            ("seed", Value::Long(5)),
            ("output_format", Value::Str("webp".into())),
            ("include_frames", Value::Str("jpeg".into())),
        ])),
    );
    assert_eq!(r.status, 200, "{}", r.text());
    let out = r.json();
    let data = out.get("data").unwrap().as_array().unwrap();
    assert_eq!(data.len(), 2);
    assert_eq!(data[0].num("seed", 0), 5);
    assert_eq!(data[1].num("seed", 0), 6);
    assert_eq!(data[0].str("format", ""), "webp");
    assert_eq!(data[0].num("frames", 0), 4);
    assert_eq!(data[0].num("width", 0), 64);
    assert_eq!(data[0].dbl("duration", 0.0), 0.5);
    assert_eq!(data[0].get("frame_images").unwrap().as_array().unwrap().len(), 4);
    assert_eq!(out.get("usage").unwrap().num("frames", 0), 8);
    let webp = unb64(data[0].str("b64_json", ""));
    assert_eq!(&webp[0..4], b"RIFF");
    assert_eq!(&webp[8..12], b"WEBP");
    let frame = unb64(data[0].get("frame_images").unwrap().as_array().unwrap()[0].as_str().unwrap());
    assert_eq!(image_decoder::decode(&frame).unwrap().width, 64);
    let again = srv.post_json(
        "/v1/videos/generations",
        "{\"prompt\":\"a balloon over a hill\",\"size\":\"64x64\",\"num_frames\":4,\"steps\":2,\"guidance\":4,\"seed\":5,\"output_format\":\"webp\"}",
    );
    assert_eq!(again.status, 200, "{}", again.text());
    assert_eq!(
        data[0].str("b64_json", ""),
        again.json().get("data").unwrap().as_array().unwrap()[0].str("b64_json", "")
    );
    for sch in ["ddim", "euler"] {
        let g = srv.post_json(
            "/v1/videos/generations",
            &format!("{{\"prompt\":\"waves\",\"size\":\"64x64\",\"num_frames\":3,\"steps\":2,\"seed\":1,\"scheduler\":\"{sch}\",\"output_format\":\"gif\"}}"),
        );
        assert_eq!(g.status, 200, "{}", g.text());
        let gj = g.json();
        let item = &gj.get("data").unwrap().as_array().unwrap()[0];
        assert_eq!(item.str("format", ""), "gif");
        assert_eq!(item.str("mime_type", ""), "image/gif");
        assert_eq!(&unb64(item.str("b64_json", ""))[0..6], b"GIF89a");
    }
    if jllm_media::diffusion::video_encoder::resolve_ffmpeg(Some("auto")).is_some() {
        let m = srv.post_json(
            "/v1/videos/generations",
            "{\"prompt\":\"waves\",\"size\":\"64x64\",\"num_frames\":3,\"steps\":2,\"seed\":1,\"output_format\":\"mp4\"}",
        );
        assert_eq!(m.status, 200, "{}", m.text());
        let mp4 = unb64(m.json().get("data").unwrap().as_array().unwrap()[0].str("b64_json", ""));
        assert_eq!(&mp4[4..8], b"ftyp");
    } else {
        eprintln!("SKIPPED: ffmpeg not available, mp4 case");
    }

    // url + files endpoint
    let url = srv.post_json(
        "/v1/videos/generations",
        "{\"prompt\":\"a dog\",\"size\":\"64x64\",\"num_frames\":2,\"steps\":1,\"response_format\":\"url\",\"seed\":1,\"output_format\":\"webp\"}",
    );
    assert_eq!(url.status, 200, "{}", url.text());
    let u = url.json().get("data").unwrap().as_array().unwrap()[0].str("url", "").to_string();
    assert!(u.contains("/v1/videos/files/") && u.ends_with(".webp"), "{u}");
    let path = &u[u.find("/v1/").unwrap()..];
    let file = srv.get(path);
    assert_eq!(file.status, 200);
    assert_eq!(file.header("content-type"), "image/webp");
    assert_eq!(&file.body[0..4], b"RIFF");
    assert_eq!(srv.get("/v1/videos/files/00ff.webp").status, 404);

    // streaming
    let r = srv.post_json(
        "/v1/videos/generations",
        "{\"prompt\":\"a cat\",\"size\":\"64x64\",\"num_frames\":3,\"steps\":3,\"guidance\":3,\"stream\":true,\"seed\":2,\"output_format\":\"gif\"}",
    );
    assert_eq!(r.status, 200, "{}", r.text());
    let text = r.text();
    assert!(text.contains("video_generation.progress"), "{text}");
    assert!(text.contains("video_generation.partial_image"), "{text}");
    assert!(text.contains("video_generation.decoding"), "{text}");
    assert!(text.contains("video_generation.completed"), "{text}");
    assert!(text.trim().ends_with("[DONE]"), "{text}");
    assert!(text.matches("video_generation.progress").count() >= 3);

    // encode endpoint
    let mut frames = Vec::new();
    for i in 0..5u8 {
        let mut rgb = vec![0u8; 48 * 32 * 3];
        for (p, px) in rgb.iter_mut().enumerate() {
            *px = i.wrapping_mul(40).wrapping_add((p % 50) as u8);
        }
        let png = jllm_media::diffusion::imaging::png(&jllm_media::diffusion::imaging::Image {
            width: 48,
            height: 32,
            rgb,
        });
        frames.push(Value::Str(b64(&png)));
    }
    let r = srv.post_json(
        "/v1/videos/encode",
        &json::write(&Value::obj([
            ("frames", Value::Array(frames)),
            ("fps", Value::Long(10)),
            ("output_format", Value::Str("webp".into())),
        ])),
    );
    assert_eq!(r.status, 200, "{}", r.text());
    let rj = r.json();
    let item = &rj.get("data").unwrap().as_array().unwrap()[0];
    assert_eq!(item.num("frames", 0), 5);
    assert_eq!(item.dbl("fps", 0.0), 10.0);
    assert_eq!(item.num("width", 0), 48);
    assert_eq!(item.str("format", ""), "webp");
    let webp = unb64(item.str("b64_json", ""));
    assert_eq!(&webp[8..12], b"WEBP");
    let empty = srv.post_json("/v1/videos/encode", "{\"frames\":[]}");
    assert_eq!(empty.status, 400);
    let badb64 = srv.post_json("/v1/videos/encode", "{\"frames\":[\"not base64 !!\"],\"output_format\":\"gif\"}");
    assert_eq!(badb64.status, 400);
    let fps0 = srv.post_json("/v1/videos/encode", &json::write(&Value::obj([
        ("frames", Value::Array(vec![Value::Str(b64(&src_png(4, 4)))])),
        ("fps", Value::Long(0)),
    ])));
    assert_eq!(fps0.status, 400);
    assert!(fps0.text().contains("fps"), "{}", fps0.text());

    // validation and access control
    for (body, want) in [
        ("{}", "prompt"),
        ("{\"prompt\":\"x\",\"size\":\"500x500\"}", "multiple of"),
        ("{\"prompt\":\"x\",\"size\":\"64x64\",\"num_frames\":99}", "num_frames"),
        ("{\"prompt\":\"x\",\"size\":\"64x64\",\"scheduler\":\"nope\"}", "scheduler"),
        ("{\"prompt\":\"x\",\"size\":\"64x64\",\"output_format\":\"avi\"}", "format"),
    ] {
        let r = srv.post_json("/v1/videos/generations", body);
        assert_eq!(r.status, 400, "{body}: {}", r.text());
        assert!(r.text().contains(want), "{body}: {}", r.text());
    }
    assert_eq!(srv.post_json("/v1/videos/generations", "{\"prompt\":\"x\",\"size\":\"64x64\",\"n\":99}").status, 400);
    assert_eq!(srv.post_json("/v1/videos/generations", "{\"prompt\":\"x\",\"size\":\"64x64\",\"fps\":500}").status, 400);
    assert_eq!(srv.post_json_noauth("/v1/videos/generations", "{\"prompt\":\"x\"}").status, 401);
    let ct = srv.request("POST", "/v1/videos/generations", Some("x"), &[("Content-Type", "text/plain"), ("Authorization", AUTH)]);
    assert_eq!(ct.status, 415);

    // models and tool
    let v1 = srv.get_auth("/v1/models").json();
    assert!(v1.get("data").unwrap().as_array().unwrap().iter().any(|m| m.str("id", "") == "tiny-video" && m.str("kind", "") == "video"));
    let loaded = srv.get_auth("/api/models/loaded").json();
    let video = loaded.as_array().unwrap().iter().find(|m| m.str("id", "") == "tiny-video").unwrap();
    assert_eq!(video.str("kind", ""), "video");
    assert!(video.get("defaults").unwrap().get("max_frames").is_some());
    let tool = media_tools::video_tool(srv.server.videos().clone(), srv.server.settings().clone());
    let text = tool
        .call(&args(&[
            ("prompt", Value::Str("a lighthouse".into())),
            ("size", Value::Str("64x64".into())),
            ("num_frames", Value::Long(3)),
            ("steps", Value::Long(2)),
            ("seed", Value::Long(9)),
        ]))
        .expect("generate_video");
    assert!(text.contains("![generated video](/v1/videos/files/"), "{text}");
    let start = text.find("(/v1/").unwrap() + 1;
    let end = text[start..].find(')').unwrap() + start;
    let link = &text[start..end];
    assert_eq!(srv.get(link).status, 200);
    let bad = tool
        .call(&args(&[
            ("prompt", Value::Str("x".into())),
            ("size", Value::Str("65x65".into())),
        ]))
        .unwrap_err();
    assert!(bad.contains("multiple of"), "{bad}");
}

fn src_png(w: usize, h: usize) -> Vec<u8> {
    jllm_media::diffusion::imaging::png(&jllm_media::diffusion::imaging::Image {
        width: w,
        height: h,
        rgb: vec![0u8; w * h * 3],
    })
}

// ------------------------------------------------------------------ audio

fn sine_wav(seconds: f64) -> Vec<u8> {
    let n = (seconds * 16000.0) as usize;
    let mut x = vec![0f32; n];
    for (i, v) in x.iter_mut().enumerate() {
        *v = (0.3 * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / 16000.0).sin()) as f32;
    }
    jllm_media::audio::wav::write16(&x, 16000)
}

#[test]
fn audio_api_transcribe_stream_speech_clips_models_and_tools() {
    let Some(whisper_dir) = whisper_fixture() else { return };
    let srv = start("", Some("audio.backend=cpu\naudio.ffmpeg=off\naudio.threads=1\n"));
    let r = srv.get("/api/audio/models");
    assert_eq!(r.status, 200);
    assert_eq!(r.text(), "[]");

    // multipart transcription without a model -> 404 OpenAI error
    let b = "----W6AUDIO";
    let wav = sine_wav(1.0);
    let body = multipart_body(b, &[("file", Some("a.wav"), Some("audio/wav"), &wav)]);
    let r = srv.post_multipart("/v1/audio/transcriptions", &format!("multipart/form-data; boundary={b}"), &body, false);
    assert_eq!(r.status, 404, "{}", r.text());
    let j = r.json();
    assert_eq!(j.get("error").unwrap().str("code", ""), "model_not_found");
    assert!(j.get("error").unwrap().str("message", "").contains("no speech-to-text model is loaded"));
    let r = srv.request("POST", "/v1/audio/speech", Some("{\"input\":\"hi\"}"), &[("Content-Type", "application/json")]);
    assert_eq!(r.status, 404);
    assert!(r.text().contains("no text-to-speech model"), "{}", r.text());
    let r = srv.request("POST", "/v1/audio/speech", Some("{nope"), &[("Content-Type", "application/json")]);
    assert_eq!(r.status, 400);

    // load the tiny Whisper checkpoint directly through AudioService
    let s = srv.server.settings().current();
    let hub = jllm_engine::loader::ModelLoader::hub(&s).unwrap();
    srv.server.audio().load(&s, &hub, "tiny-stt", "tiny-stt", &whisper_dir).expect("tiny-whisper load");
    let models = srv.get("/api/audio/models").json();
    let first = &models.as_array().unwrap()[0];
    assert_eq!(first.str("id", ""), "tiny-stt");
    assert_eq!(first.str("kind", ""), "speech-to-text");
    assert_eq!(first.get("multilingual").unwrap().as_bool(), Some(false));
    let v1 = srv.get("/v1/models").json();
    assert_eq!(v1.get("data").unwrap().as_array().unwrap()[0].str("id", ""), "tiny-stt");
    assert_eq!(v1.get("data").unwrap().as_array().unwrap()[0].str("kind", ""), "speech-to-text");

    // transcription formats
    let wav15 = sine_wav(1.5);
    let body = multipart_body(
        b,
        &[
            ("file", Some("a.wav"), Some("audio/wav"), &wav15),
            ("model", None, None, b"whisper-1"),
        ],
    );
    let r = srv.post_multipart("/v1/audio/transcriptions", &format!("multipart/form-data; boundary={b}"), &body, false);
    assert_eq!(r.status, 200, "{}", r.text());
    assert!(r.json().get("text").is_some());
    let body = multipart_body(
        b,
        &[
            ("file", Some("a.wav"), Some("audio/wav"), &wav15),
            ("response_format", None, None, b"verbose_json"),
            ("timestamp_granularities[]", None, None, b"word"),
            ("timestamp_granularities[]", None, None, b"segment"),
        ],
    );
    let r = srv.post_multipart("/v1/audio/transcriptions", &format!("multipart/form-data; boundary={b}"), &body, false);
    assert_eq!(r.status, 200, "{}", r.text());
    let j = r.json();
    assert_eq!(j.str("task", ""), "transcribe");
    assert_eq!(j.dbl("duration", 0.0), 1.5);
    assert!(j.get("segments").unwrap().as_array().is_some());
    let body = multipart_body(
        b,
        &[
            ("file", Some("a.wav"), Some("audio/wav"), &wav15),
            ("response_format", None, None, b"srt"),
        ],
    );
    let r = srv.post_multipart("/v1/audio/transcriptions", &format!("multipart/form-data; boundary={b}"), &body, false);
    assert_eq!(r.status, 200, "{}", r.text());
    assert!(r.header("content-type").starts_with("text/plain"), "{}", r.header("content-type"));
    let body = multipart_body(
        b,
        &[
            ("file", Some("a.wav"), Some("audio/wav"), &wav15),
            ("response_format", None, None, b"vtt"),
        ],
    );
    let r = srv.post_multipart("/v1/audio/transcriptions", &format!("multipart/form-data; boundary={b}"), &body, false);
    assert_eq!(r.status, 200, "{}", r.text());
    assert!(r.text().contains("WEBVTT"), "{}", r.text());
    let body = multipart_body(
        b,
        &[
            ("file", Some("a.wav"), Some("audio/wav"), &wav15),
            ("stream", None, None, b"true"),
        ],
    );
    let r = srv.post_multipart("/v1/audio/transcriptions", &format!("multipart/form-data; boundary={b}"), &body, false);
    assert_eq!(r.status, 200, "{}", r.text());
    assert!(r.header("content-type").starts_with("text/event-stream"), "{}", r.header("content-type"));
    assert!(r.text().contains("\"type\":\"transcript.text.done\""), "{}", r.text());
    assert!(r.text().contains("data: [DONE]"), "{}", r.text());
    let body = multipart_body(
        b,
        &[
            ("file", Some("a.wav"), Some("audio/wav"), &wav15),
            ("response_format", None, None, b"xml"),
        ],
    );
    let r = srv.post_multipart("/v1/audio/transcriptions", &format!("multipart/form-data; boundary={b}"), &body, false);
    assert_eq!(r.status, 400);
    assert_eq!(r.json().get("error").unwrap().str("type", ""), "invalid_request_error");
    let body = multipart_body(b, &[("model", None, None, b"x")]);
    let r = srv.post_multipart("/v1/audio/transcriptions", &format!("multipart/form-data; boundary={b}"), &body, false);
    assert_eq!(r.status, 400, "{}", r.text());
    let body = multipart_body(b, &[("file", Some("a.wav"), Some("audio/wav"), &wav15)]);
    let r = srv.post_multipart("/v1/audio/translations", &format!("multipart/form-data; boundary={b}"), &body, false);
    assert_eq!(r.status, 400, "{}", r.text());
    assert!(r.text().contains("English-only"), "{}", r.text());
    let body = multipart_body(b, &[("file", Some("x.mp3"), Some("audio/mpeg"), b"ID3 not a real mp3")]);
    let r = srv.post_multipart("/v1/audio/transcriptions", &format!("multipart/form-data; boundary={b}"), &body, false);
    assert_eq!(r.status, 400, "{}", r.text());

    // clip store
    let wav5 = sine_wav(0.5);
    let r = srv.request_bytes(
        "POST",
        "/api/audio/files?label=mine",
        &wav5,
        &[("Content-Type", "audio/wav")],
    );
    assert_eq!(r.status, 200, "{}", r.text());
    let clip = r.json();
    assert_eq!(clip.dbl("seconds", 0.0), 0.5);
    let id = clip.str("id", "").to_string();
    let back = srv.get(&format!("/api/audio/files/{id}"));
    assert_eq!(back.status, 200);
    assert!(back.header("content-type").starts_with("audio/wav"));
    assert_eq!(jllm_media::audio::wav::read(&back.body).unwrap().length(), 8000);
    let bad = srv.request_bytes("POST", "/api/audio/files", b"garbage", &[("Content-Type", "audio/wav")]);
    assert_eq!(bad.status, 400);

    // tools
    let tools = media_tools::audio_tools(srv.server.audio().clone());
    let transcribe = tools.iter().find(|t| t.name() == "transcribe_audio").unwrap();
    let out = transcribe.call(&args(&[("audio_id", Value::Str(id.clone()))])).expect("transcribe_audio");
    assert!(!out.is_empty());
    let speak = tools.iter().find(|t| t.name() == "speak").unwrap();
    let err = speak.call(&args(&[("text", Value::Str("hello".into()))])).unwrap_err();
    assert!(err.contains("no text-to-speech model"), "{err}");
    let missing = transcribe.call(&args(&[("audio_id", Value::Str("nope".into()))])).unwrap_err();
    assert!(missing.contains("no audio clip"), "{missing}");

    let del = srv.request("DELETE", &format!("/api/audio/files/{id}"), None, &[]);
    assert_eq!(del.status, 200);
    assert_eq!(del.json().get("deleted").unwrap().as_bool(), Some(true));
    assert_eq!(srv.get(&format!("/api/audio/files/{id}")).status, 404);
    let unload = srv.request("DELETE", "/api/models/loaded?id=tiny-stt", None, &[]);
    assert_eq!(unload.status, 200, "{}", unload.text());
    assert_eq!(srv.get("/api/audio/models").text(), "[]");

    // no TTS model: voices endpoint is 404 with the plain error body
    let voices = srv.get("/api/audio/voices");
    assert_eq!(voices.status, 404);
    assert!(voices.json().get("error").is_some());
}

// ------------------------------------------------------------------ model management / inspect

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let p = e.path();
        let t = to.join(e.file_name());
        if p.is_dir() {
            copy_dir(&p, &t);
        } else {
            std::fs::copy(&p, &t).unwrap();
        }
    }
}

fn wait_job(srv: &Server, job_id: &str) -> Value {
    let deadline = std::time::Instant::now() + Duration::from_secs(120);
    loop {
        let jobs = srv.get("/api/jobs").json();
        let j = jobs
            .as_array()
            .unwrap()
            .iter()
            .find(|j| j.str("id", "") == job_id)
            .cloned()
            .unwrap();
        let state = j.str("state", "");
        if state == "DONE" || state == "FAILED" || state == "CANCELLED" || state == "TIMEOUT" {
            return j;
        }
        if std::time::Instant::now() > deadline {
            return j;
        }
        thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn media_model_load_and_unload_jobs_from_local_folders() {
    let tiny_sd = fixture("media/diffusion/repo/tiny-sd");
    let adapter = fixture("media/diffusion/repo/tiny-motion-adapter");
    let Some(whisper_dir) = whisper_fixture() else { return };
    if !tiny_sd.join("unet/diffusion_pytorch_model.safetensors").is_file() || !adapter.join("config.json").is_file() {
        eprintln!("SKIPPED: tiny media fixtures not present");
        return;
    }
    let root = tempfile::tempdir().unwrap();
    copy_dir(&tiny_sd, &root.path().join("local_tiny-sd"));
    copy_dir(&adapter, &root.path().join("local_tiny-motion-adapter"));
    copy_dir(&whisper_dir, &root.path().join("local_tiny-whisper"));
    let init = format!(
        "model.dir={}\nmodel.low-disk=true\nimage.backend=cpu\nvideo.backend=cpu\naudio.backend=cpu\naudio.threads=1\naudio.ffmpeg=off\nvideo.base-model=local/tiny-sd\n",
        root.path().display()
    );
    let srv = start("", Some(&init));

    // image model: local diffusers folder is picked up as an image model and loaded through the job queue
    let r = srv.post_json_noauth("/api/models/load", "{\"source\":\"local/tiny-sd\"}");
    assert_eq!(r.status, 200, "{}", r.text());
    let job = r.json();
    assert_eq!(job.str("kind", ""), "LOAD");
    let done = wait_job(&srv, job.str("id", ""));
    assert_eq!(done.str("state", ""), "DONE", "{}", json::write(&done));
    let loaded = srv.get("/api/models/loaded").json();
    let image = loaded.as_array().unwrap().iter().find(|m| m.str("id", "") == "local/tiny-sd").unwrap();
    assert_eq!(image.str("kind", ""), "image");
    let v1 = srv.get("/v1/models").json();
    assert!(v1.get("data").unwrap().as_array().unwrap().iter().any(|m| m.str("kind", "") == "image"));
    let del = srv.request("DELETE", "/api/models/loaded?id=local/tiny-sd", None, &[]);
    assert_eq!(del.status, 200, "{}", del.text());

    // video adapters are recognised by config.json and loaded on the configured SD 1.x base
    let r = srv.post_json_noauth("/api/models/load", "{\"source\":\"local/tiny-motion-adapter\"}");
    assert_eq!(r.status, 200, "{}", r.text());
    let job = r.json();
    let done = wait_job(&srv, job.str("id", ""));
    assert_eq!(done.str("state", ""), "DONE", "{}", json::write(&done));
    let loaded = srv.get("/api/models/loaded").json();
    let video = loaded.as_array().unwrap().iter().find(|m| m.str("kind", "") == "video").unwrap();
    assert_eq!(video.str("id", ""), "local/tiny-motion-adapter");
    assert!(video.get("defaults").unwrap().get("max_frames").is_some());
    let del = srv.request("DELETE", "/api/models/loaded?id=local/tiny-motion-adapter", None, &[]);
    assert_eq!(del.status, 200, "{}", del.text());

    // Whisper checkpoints are recognised after the download step and loaded by AudioService
    let r = srv.post_json_noauth("/api/models/load", "{\"source\":\"local/tiny-whisper\"}");
    assert_eq!(r.status, 200, "{}", r.text());
    let job = r.json();
    let done = wait_job(&srv, job.str("id", ""));
    assert_eq!(done.str("state", ""), "DONE", "{}", json::write(&done));
    let audio_models = srv.get("/api/audio/models").json();
    let a = audio_models.as_array().unwrap().iter().find(|m| m.str("id", "") == "local/tiny-whisper").unwrap();
    assert_eq!(a.str("kind", ""), "speech-to-text");
    let del = srv.request("DELETE", "/api/models/loaded?id=local/tiny-whisper", None, &[]);
    assert_eq!(del.status, 200, "{}", del.text());
    assert_eq!(srv.get("/api/audio/models").text(), "[]");
}

struct FakeHub {
    port: u16,
}

impl FakeHub {
    fn start(repos: HashMap<String, Vec<(String, Vec<u8>)>>) -> FakeHub {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        thread::spawn(move || {
            for stream in l.incoming() {
                let Ok(mut s) = stream else { continue };
                let mut buf = Vec::new();
                let mut tmp = [0u8; 1024];
                // read the request head
                loop {
                    match s.read(&mut tmp) {
                        Ok(0) => break,
                        Ok(n) => {
                            buf.extend_from_slice(&tmp[..n]);
                            if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
                let text = String::from_utf8_lossy(&buf);
                let path = text.lines().next().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("/");
                let (status, body) = if let Some(rest) = path.strip_prefix("/api/models/") {
                    let repo = rest.split("/revision/").next().unwrap_or("");
                    match repos.get(repo) {
                        Some(files) => {
                            let sib: Vec<String> = files
                                .iter()
                                .map(|(n, b)| format!("{{\"rfilename\":{},\"size\":{}}}", json::write(&Value::Str(n.clone())), b.len()))
                                .collect();
                            (
                                "200 OK",
                                format!("{{\"id\":{},\"sha\":\"abc\",\"siblings\":[{}]}}", json::write(&Value::Str(repo.to_string())), sib.join(",")).into_bytes(),
                            )
                        }
                        None => ("404 Not Found", b"{}".to_vec()),
                    }
                } else {
                    let mut found: Option<&[u8]> = None;
                    for (repo, files) in &repos {
                        let prefix = format!("/{repo}/resolve/main/");
                        if let Some(name) = path.strip_prefix(&prefix)
                            && let Some((_, b)) = files.iter().find(|(n, _)| n == name)
                        {
                            found = Some(b);
                            break;
                        }
                    }
                    match found {
                        Some(b) => ("200 OK", b.to_vec()),
                        None => ("404 Not Found", b"{}".to_vec()),
                    }
                };
                let head = format!(
                    "HTTP/1.1 {status}\r\nConnection: close\r\nContent-Length: {}\r\nContent-Type: application/json\r\n\r\n",
                    body.len()
                );
                let _ = s.write_all(head.as_bytes());
                let _ = s.write_all(&body);
                let _ = s.flush();
            }
        });
        FakeHub { port }
    }

    fn url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }
}

#[test]
fn hub_inspect_lists_diffusers_and_motion_adapter_image_files() {
    let index = b"{\"_class_name\":\"StableDiffusionPipeline\",\"unet\":[\"diffusers\",\"UNet2DConditionModel\"],\"scheduler\":[\"diffusers\",\"EulerDiscreteScheduler\"],\"tokenizer\":[\"transformers\",\"CLIPTokenizer\"],\"feature_extractor\":[\"transformers\",\"CLIPImageProcessor\"]}".to_vec();
    let mut repos = HashMap::new();
    repos.insert(
        "org/sd".to_string(),
        vec![
            ("model_index.json".into(), index),
            ("unet/config.json".into(), b"{}".to_vec()),
            ("unet/diffusion_pytorch_model.fp16.safetensors".into(), b"f".to_vec()),
            ("unet/diffusion_pytorch_model.safetensors".into(), b"p".to_vec()),
            ("scheduler/scheduler_config.json".into(), b"{}".to_vec()),
            ("tokenizer/tokenizer_config.json".into(), b"{}".to_vec()),
            ("feature_extractor/preprocessor_config.json".into(), b"{}".to_vec()),
        ],
    );
    repos.insert(
        "org/adapter".to_string(),
        vec![
            ("config.json".into(), b"{\"_class_name\":\"MotionAdapter\"}".to_vec()),
            ("diffusion_pytorch_model.fp16.safetensors".into(), b"w".to_vec()),
            ("diffusion_pytorch_model.safetensors".into(), b"v".to_vec()),
        ],
    );
    let hub = FakeHub::start(repos);
    let srv = start("", None);
    srv.server
        .settings()
        .update(
            Some(&IndexMap::from([
                ("hub.endpoint".to_string(), hub.url()),
                ("hub.timeout-ms".to_string(), "5000".to_string()),
            ])),
            None,
        )
        .unwrap();
    let r = srv.get("/api/hub/inspect?source=org/sd");
    assert_eq!(r.status, 200, "{}", r.text());
    let j = r.json();
    assert_eq!(j.get("diffusers").unwrap().as_bool(), Some(true));
    assert_eq!(j.get("video").unwrap().as_bool(), Some(false));
    assert_eq!(j.get("gguf").unwrap().as_bool(), Some(false));
    let names: Vec<String> = j
        .get("imageFiles")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f.str("name", "").to_string())
        .collect();
    assert_eq!(
        names,
        vec![
            "model_index.json",
            "unet/config.json",
            "unet/diffusion_pytorch_model.fp16.safetensors",
            "scheduler/scheduler_config.json",
            "tokenizer/tokenizer_config.json"
        ]
    );
    let r = srv.get("/api/hub/inspect?source=org/adapter");
    assert_eq!(r.status, 200, "{}", r.text());
    let j = r.json();
    assert_eq!(j.get("video").unwrap().as_bool(), Some(true));
    assert_eq!(j.get("diffusers").unwrap().as_bool(), Some(false));
    let names: Vec<String> = j
        .get("imageFiles")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f.str("name", "").to_string())
        .collect();
    assert_eq!(
        names,
        vec!["config.json", "diffusion_pytorch_model.fp16.safetensors"]
    );
}

fn collect_files(root: &Path, rel: &Path, out: &mut Vec<(String, Vec<u8>)>) {
    for e in std::fs::read_dir(root.join(rel)).unwrap() {
        let e = e.unwrap();
        let name = e.file_name().to_string_lossy().to_string();
        let r = rel.join(&name);
        let p = e.path();
        if p.is_dir() {
            collect_files(root, &r, out);
        } else {
            out.push((r.to_string_lossy().replace('\\', "/"), std::fs::read(&p).unwrap()));
        }
    }
}

#[test]
fn hub_download_jobs_for_image_and_adapter() {
    let tiny_sd = fixture("media/diffusion/repo/tiny-sd");
    let adapter = fixture("media/diffusion/repo/tiny-motion-adapter");
    if !tiny_sd.join("unet/diffusion_pytorch_model.safetensors").is_file() || !adapter.join("config.json").is_file() {
        eprintln!("SKIPPED: tiny media fixtures not present");
        return;
    }
    let mut image_files = Vec::new();
    collect_files(&tiny_sd, Path::new(""), &mut image_files);
    let mut adapter_files = Vec::new();
    collect_files(&adapter, Path::new(""), &mut adapter_files);
    // keep the fake Hub listing small: adapter config + both weights; image all tiny-sd files
    let mut repos = HashMap::new();
    repos.insert("org/sd".to_string(), image_files);
    repos.insert("org/adapter".to_string(), adapter_files);
    let hub = FakeHub::start(repos);
    let local = tempfile::tempdir().unwrap();
    copy_dir(&tiny_sd, &local.path().join("local_tiny-sd"));
    let srv = start("", None);
    srv.server
        .settings()
        .update(
            Some(&IndexMap::from([
                ("hub.endpoint".to_string(), hub.url()),
                ("hub.timeout-ms".to_string(), "5000".to_string()),
                ("model.dir".to_string(), local.path().display().to_string()),
                ("model.low-disk".to_string(), "true".to_string()),
                ("video.base-model".to_string(), "local/tiny-sd".to_string()),
            ])),
            None,
        )
        .unwrap();
    let r = srv.post_json_noauth("/api/models/download", "{\"source\":\"org/sd\"}");
    assert_eq!(r.status, 200, "{}", r.text());
    let job = r.json();
    assert_eq!(job.str("kind", ""), "DOWNLOAD");
    let done = wait_job(&srv, job.str("id", ""));
    assert_eq!(done.str("state", ""), "DONE", "{}", json::write(&done));
    assert!(local.path().join("org_sd/model_index.json").is_file());
    assert!(local.path().join("org_sd/unet/diffusion_pytorch_model.safetensors").is_file());
    let r = srv.post_json_noauth("/api/models/download", "{\"source\":\"org/adapter\"}");
    assert_eq!(r.status, 200, "{}", r.text());
    let job = r.json();
    let done = wait_job(&srv, job.str("id", ""));
    assert_eq!(done.str("state", ""), "DONE", "{}", json::write(&done));
    assert!(local.path().join("org_adapter/config.json").is_file());
}

#[test]
fn media_model_validation_and_inspect_local_errors() {
    let srv = start("", None);
    // video.enabled=false refuses video load jobs with 409
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("models");
    std::fs::create_dir_all(root.join("org_adapter")).unwrap();
    std::fs::write(
        root.join("org_adapter/config.json"),
        "{\"_class_name\":\"MotionAdapter\"}",
    )
    .unwrap();
    std::fs::write(root.join("org_adapter/diffusion_pytorch_model.safetensors"), b"x").unwrap();
    let settings_file = srv.server.settings().file().to_path_buf();
    std::fs::write(&settings_file, format!("video.enabled=false\nmodel.dir={}\n", root.display())).unwrap();
    // reloading settings service is not part of the server API; use update instead
    srv.server
        .settings()
        .update(
            Some(&IndexMap::from([
                ("video.enabled".to_string(), "false".to_string()),
                ("model.dir".to_string(), root.display().to_string()),
            ])),
            None,
        )
        .unwrap();
    let r = srv.post_json_noauth("/api/models/load", "{\"source\":\"org/adapter\"}");
    assert_eq!(r.status, 409, "{}", r.text());
    assert!(r.text().contains("video.enabled=false"), "{}", r.text());

    // deleting a loaded media model is refused through local models listing
    // (a local adapter is listed as video-adapter)
    let local = srv.get("/api/models/local").json();
    let list = local.as_array().unwrap();
    assert!(list.iter().any(|m| m.str("format", "") == "video-adapter"), "{}", json::write(&local));

    // inspect errors for local file source and bad links
    let r = srv.get("/api/hub/inspect?source=%2Ftmp%2Fx.gguf");
    assert_eq!(r.status, 400);
    assert!(r.text().contains("a local file"), "{}", r.text());
}

// silence unused helper warnings in case a test above takes a skip branch
#[allow(dead_code)]
fn _unused(_: &Path, _: &Value) {}
