//! Port of `web/tools/ImageToolSupport.java`, `GenerateImageTool.java` and `EditImageTool.java`: running a request
//! on a loaded image model through D4's `ImageApi`, keeping the pictures in `ImageService`'s `ImageStore`, building an
//! inpainting mask from a fractional region, and telling the model (in text) where the pictures are.
#![forbid(unsafe_code)]

use super::builtin_tools::arg_dbl;
use super::chat_support::strip_java;
use super::image_service::{ImageModel, ImageService};
use super::tools::Tool;
use indexmap::IndexMap;
use jllm_base::Value;
use jllm_media::diffusion::image_api;
use jllm_media::diffusion::imaging::{self, Image};
use jllm_tokenizer::jregex::JavaRegex;

const FILE_PATTERN: &str = "([0-9a-f]{24})";

fn schema(props: &[(&str, &str, &str, bool)]) -> Value {
    let mut properties = IndexMap::new();
    let mut required = Vec::new();
    for (name, ty, desc, req) in props {
        properties.insert(
            (*name).to_string(),
            Value::obj([("type", Value::Str((*ty).to_string())), ("description", Value::Str((*desc).to_string()))]),
        );
        if *req {
            required.push(Value::Str((*name).to_string()));
        }
    }
    Value::obj([
        ("type", Value::Str("object".into())),
        ("properties", Value::Object(properties)),
        ("required", Value::Array(required)),
    ])
}

fn java_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else if a < b { a } else { b }
}

fn java_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else if a > b { a } else { b }
}

fn clamp01(v: f64) -> f64 {
    java_max(0.0, java_min(1.0, v))
}

fn java_round_i64(x: f64) -> i64 {
    if x.is_nan() { 0 } else { (x + 0.5).floor() as i64 }
}

fn format_fixed_1(v: f64) -> String {
    // Java String.format(Locale.ROOT, "%.1f", v): round half-up
    let scaled = (v * 10.0 + 0.5).floor() / 10.0;
    format!("{scaled:.1}")
}

/// `ImageToolSupport`: what `GenerateImageTool` and `EditImageTool` share.
pub struct ImageToolSupport;

impl ImageToolSupport {
    /// The two image tools, for registration (`ImageToolSupport.all`).
    pub fn all(images: std::sync::Arc<ImageService>) -> Vec<std::sync::Arc<dyn Tool>> {
        vec![
            std::sync::Arc::new(GenerateImageTool { images: images.clone() }),
            std::sync::Arc::new(EditImageTool { images }),
        ]
    }

    /// Runs the request and returns the text for the model.
    pub fn run(
        images: &ImageService,
        model: &std::sync::Arc<ImageModel>,
        mut body: IndexMap<String, Value>,
        image: Option<&[u8]>,
        mask: Option<&[u8]>,
        edit: bool,
    ) -> Result<String, String> {
        let _lease = model.lease()?;
        body.insert("response_format".into(), Value::Str("url".into()));
        let out = {
            let mut pipe = model.pipeline().lock().unwrap_or_else(|e| e.into_inner());
            let mut store = images.store().lock().unwrap_or_else(|e| e.into_inner());
            image_api::run(&mut pipe, model.id(), &body, image, mask, edit, &mut store, "", None)
        };
        let out = match out {
            Ok(v) => v,
            Err(e) => return Err(e.message),
        };
        let data = out.get("data").and_then(Value::as_array).cloned().unwrap_or_default();
        model.count_images(data.len());
        let timing = out.get("timing").and_then(Value::as_object).cloned().unwrap_or_default();
        let first = data.first().cloned().unwrap_or(Value::Null);
        let mut sb = String::new();
        if data.len() == 1 {
            sb.push_str("Generated 1 image");
        } else {
            sb.push_str(&format!("Generated {} images", data.len()));
        }
        sb.push_str(" with ");
        sb.push_str(model.id());
        sb.push_str(&format!(
            " ({}x{}, seed {}, {} s):\n",
            first.num("width", 0),
            first.num("height", 0),
            first.num("seed", 0),
            format_fixed_1(timing.get("seconds").and_then(Value::as_f64).unwrap_or(0.0))
        ));
        for (i, d) in data.iter().enumerate() {
            sb.push_str(&format!("![generated image {}]({})\n", i + 1, d.str("url", "")));
        }
        sb.push_str("The picture is shown to the user in the chat. Pass its link as `image` to edit_image to change it.");
        Ok(sb)
    }

    /// The PNG of a picture from this chat: its link (`/v1/images/files/<id>.png`) or just the id.
    pub fn stored(images: &ImageService, reference: &str) -> Result<Vec<u8>, String> {
        let re = JavaRegex::new(FILE_PATTERN).map_err(|e| e.to_string())?;
        let found = re.find_iter(reference).next().map(|(a, b)| &reference[a..b]);
        let Some(id) = found else {
            return Err("image must be the link of a picture generated earlier (/v1/images/files/<id>.png)".into());
        };
        let png = images.store().lock().unwrap_or_else(|e| e.into_inner()).get(id);
        png.ok_or_else(|| {
            "that picture is no longer available (the server keeps the latest ones): generate it again".to_string()
        })
    }

    /// A black picture of the image's size with a white rectangle: the region (fractions of the width / height) to
    /// repaint.
    pub fn region_mask(png: &[u8], region: &IndexMap<String, Value>) -> Result<Vec<u8>, String> {
        let img = imaging::decode(png).map_err(|e| e.to_string())?;
        let w = img.width;
        let h = img.height;
        let x = clamp01(region_dbl(region, "x", 0.0));
        let y = clamp01(region_dbl(region, "y", 0.0));
        let rw = clamp01(region_dbl(region, "width", 1.0));
        let rh = clamp01(region_dbl(region, "height", 1.0));
        let x0 = java_round_i64(x * w as f64);
        let y0 = java_round_i64(y * h as f64);
        let x1 = java_round_i64(java_min(1.0, x + rw) * w as f64);
        let y1 = java_round_i64(java_min(1.0, y + rh) * h as f64);
        let mut rgb = vec![0u8; w * h * 3];
        let x0 = x0.max(0) as usize;
        let y0 = y0.max(0) as usize;
        let x1 = (x1.max(0) as usize).min(w);
        let y1 = (y1.max(0) as usize).min(h);
        for yy in y0..y1 {
            for xx in x0..x1 {
                let o = (yy * w + xx) * 3;
                rgb[o] = 255;
                rgb[o + 1] = 255;
                rgb[o + 2] = 255;
            }
        }
        let out_img = Image::new(w, h, rgb).map_err(|e| e.to_string())?;
        Ok(imaging::png(&out_img))
    }

    /// Copies the optional generation settings of a tool call into the request.
    pub fn copy_options(args: &IndexMap<String, Value>, body: &mut IndexMap<String, Value>) {
        for k in ["negative_prompt", "steps", "guidance", "seed", "size", "scheduler", "n"] {
            if let Some(v) = args.get(k)
                && !v.is_null()
            {
                body.insert(k.to_string(), v.clone());
            }
        }
    }
}

fn region_dbl(m: &IndexMap<String, Value>, key: &str, def: f64) -> f64 {
    match m.get(key) {
        Some(Value::Long(n)) => *n as f64,
        Some(Value::Double(d)) => *d,
        Some(Value::Float(f)) => f64::from(*f),
        _ => def,
    }
}

fn arg_str<'a>(args: &'a IndexMap<String, Value>, key: &str, def: &'a str) -> &'a str {
    match args.get(key) {
        Some(Value::Str(s)) => s.as_str(),
        _ => def,
    }
}

fn resolve_for_tool(images: &ImageService, model: Option<&str>) -> Result<std::sync::Arc<ImageModel>, String> {
    images.resolve(model).map_err(|_| {
        "no image model is loaded; ask the user to load one on the Models page (for example stabilityai/sd-turbo)".to_string()
    })
}

/// `GenerateImageTool`: a picture from a text prompt with the loaded image model; the chat shows it inline.
pub struct GenerateImageTool {
    images: std::sync::Arc<ImageService>,
}

impl Tool for GenerateImageTool {
    fn name(&self) -> &str {
        "generate_image"
    }
    fn description(&self) -> &str {
        "Draw a picture from a text description with the image model that is loaded (Stable Diffusion). The picture is shown to the user in the chat. Write the prompt in English as a short list of what the picture shows, its style and lighting, e.g. 'a red fox in a snowy forest, golden hour, detailed fur, photo'. Returns the link of the picture."
    }
    fn parameters(&self) -> Value {
        schema(&[
            ("prompt", "string", "what the picture should show (English works best)", true),
            ("negative_prompt", "string", "what it should not show, e.g. 'blurry, low quality' (optional)", false),
            ("size", "string", "width x height in pixels, e.g. 512x512 (optional; a multiple of 64)", false),
            ("steps", "integer", "denoising steps (optional; the model's default is used when left out)", false),
            ("seed", "integer", "random seed for a reproducible picture (optional)", false),
        ])
    }
    fn source(&self) -> &str {
        "builtin"
    }
    fn call(&self, args: &IndexMap<String, Value>) -> Result<String, String> {
        let prompt = strip_java(arg_str(args, "prompt", "")).to_string();
        if prompt.is_empty() {
            return Err("prompt is required".into());
        }
        let mut body = IndexMap::new();
        body.insert("prompt".into(), Value::Str(prompt));
        body.insert("n".into(), Value::Long(1));
        ImageToolSupport::copy_options(args, &mut body);
        body.insert("n".into(), Value::Long(1));
        let model = resolve_for_tool(&self.images, None)?;
        ImageToolSupport::run(&self.images, &model, body, None, None, false)
    }
}

/// `EditImageTool`: changes a picture the chat made earlier — redraws it with a new prompt (image to image), or only
/// a rectangle of it (inpainting).
pub struct EditImageTool {
    images: std::sync::Arc<ImageService>,
}

impl Tool for EditImageTool {
    fn name(&self) -> &str {
        "edit_image"
    }
    fn description(&self) -> &str {
        "Change a picture that generate_image (or an earlier edit_image) made: give its link as `image` and describe how it should look now. Without `region` the whole picture is redrawn, `strength` telling how much (0.3 keeps most of it, 0.8 changes a lot). With `region` (a rectangle in fractions of the width and height, x and y of its top-left corner) only that part is repainted and the rest stays as it is. The result is shown to the user in the chat."
    }
    fn parameters(&self) -> Value {
        let mut s = schema(&[
            (
                "image",
                "string",
                "link of the picture to change, as returned by generate_image: /v1/images/files/<id>.png",
                true,
            ),
            ("prompt", "string", "how the picture (or the region) should look now", true),
            ("strength", "number", "0..1, how much of the picture is redrawn (optional, default 0.6; 1 for a region)", false),
            ("negative_prompt", "string", "what it should not show (optional)", false),
            ("steps", "integer", "denoising steps (optional)", false),
            ("seed", "integer", "random seed (optional)", false),
        ]);
        if let Value::Object(m) = &mut s
            && let Some(Value::Object(props)) = m.get_mut("properties")
        {
            props.insert(
                "region".into(),
                Value::obj([
                    ("type", Value::Str("object".into())),
                    (
                        "description",
                        Value::Str("optional rectangle to repaint, fractions of the picture: x, y (top-left corner), width, height, each 0..1".into()),
                    ),
                    (
                        "properties",
                        Value::obj([
                            ("x", Value::obj([("type", Value::Str("number".into()))])),
                            ("y", Value::obj([("type", Value::Str("number".into()))])),
                            ("width", Value::obj([("type", Value::Str("number".into()))])),
                            ("height", Value::obj([("type", Value::Str("number".into()))])),
                        ]),
                    ),
                ]),
            );
        }
        s
    }
    fn source(&self) -> &str {
        "builtin"
    }
    fn call(&self, args: &IndexMap<String, Value>) -> Result<String, String> {
        let prompt = strip_java(arg_str(args, "prompt", "")).to_string();
        if prompt.is_empty() {
            return Err("prompt is required".into());
        }
        let png = ImageToolSupport::stored(&self.images, arg_str(args, "image", ""))?;
        let mut body = IndexMap::new();
        body.insert("prompt".into(), Value::Str(prompt));
        ImageToolSupport::copy_options(args, &mut body);
        body.insert("n".into(), Value::Long(1));
        body.shift_remove("size");
        body.insert("size".into(), Value::Str("auto".into()));
        let mask = match args.get("region") {
            Some(Value::Object(region)) => Some(ImageToolSupport::region_mask(&png, region)?),
            _ => None,
        };
        let strength = arg_dbl(args, "strength", if mask.is_some() { 1.0 } else { 0.6 });
        let strength = java_max(0.05, java_min(1.0, strength));
        body.insert("strength".into(), Value::Double(strength));
        let model = resolve_for_tool(&self.images, None)?;
        ImageToolSupport::run(&self.images, &model, body, Some(&png), mask.as_deref(), true)
    }
}
