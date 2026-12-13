//! Picture front end (work package V1): decoding, resizing, preprocessing, the picture parts of a chat request.
//!
//! Port of `vision/ImageDecoder.java`, `Resize.java`, `Preprocess.java`, `ImageParts.java`, `ImageFetcher.java`,
//! `Rgb.java` and the engine-free parts of `MediaChat.java`.

mod bmp;
pub mod image_decoder;
pub mod image_fetcher;
pub mod image_parts;
pub mod media_chat;
pub mod preprocess;
pub mod resize;
pub mod rgb;

pub use image_fetcher::ImageFetcher;
pub use image_parts::{BadImage, Extracted};
pub use preprocess::{Limits, Pixels, Prepared, Projector, VisionParams};
pub use resize::{Algo, Pad, Size, SizeRule};
pub use rgb::Rgb;
