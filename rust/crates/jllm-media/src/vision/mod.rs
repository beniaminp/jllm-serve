//! Picture front end and vision encoders: decoding, resizing, preprocessing, the picture parts of a chat request
//! (work package V1), `ClipModel`, `Mat`, `Mmproj`, `VMath`, `ClipCpu`, `VisionEncoder` (V2), `VisionContext`,
//! `MediaChat.render` (V3) and `ClipMetal` (V4).
//!
//! Port of `vision/ImageDecoder.java`, `Resize.java`, `Preprocess.java`, `ImageParts.java`, `ImageFetcher.java`,
//! `Rgb.java`, `ClipModel.java`, `Mat.java`, `Mmproj.java`, `VMath.java`, `ClipCpu.java`, `ClipMetal.java`,
//! `VisionEncoder.java`, `VisionEncoders.java`, `VisionContext.java` and `MediaChat.java`.

mod bmp;
pub mod clip_cpu;
pub mod clip_metal;
pub mod clip_model;
pub mod image_decoder;
pub mod image_fetcher;
pub mod image_parts;
pub mod media_chat;
pub mod mmproj;
pub mod preprocess;
pub mod resize;
pub mod rgb;
pub mod vision_context;
pub mod vision_encoder;
pub mod vmath;

pub use clip_cpu::ClipCpu;
pub use clip_metal::ClipMetal;
pub use clip_model::{Act, ClipModel, Layer, Mat};
pub use image_fetcher::ImageFetcher;
pub use image_parts::{BadImage, Extracted};
pub use preprocess::{Limits, Pixels, Prepared, Projector, VisionParams};
pub use resize::{Algo, Pad, Size, SizeRule};
pub use rgb::Rgb;
pub use vision_context::{Options, VisionContext};
pub use vision_encoder::{Encoded, VisionEncoder};
