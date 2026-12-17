//! Port of `vision/VisionEncoder.java`: what one preprocessed picture becomes and the device-independent encoder
//! interface (implemented by [`super::clip_cpu::ClipCpu`]; `ClipMetal` is WP V4).
#![forbid(unsafe_code)]

use super::preprocess::Pixels;
use jllm_base::Result;

/// What one preprocessed image becomes.
#[derive(Clone, Debug)]
pub struct Encoded {
    /// `tokens x dim` floats: one embedding per image token, in the text model's embedding space.
    pub embd: Vec<f32>,
    /// Number of image tokens.
    pub tokens: usize,
    /// Tokens per row of the output grid (Qwen-VL: the merged patch grid; 0 when the tokens are not a grid).
    pub nx: i32,
    /// Rows of the output grid.
    pub ny: i32,
    /// Qwen3-VL: features from intermediate layers of the vision transformer, each `tokens x dim` like `embd`;
    /// `None` otherwise.
    pub deepstack: Option<Vec<Vec<f32>>>,
}

impl Encoded {
    pub fn new(embd: Vec<f32>, tokens: usize, nx: i32, ny: i32, deepstack: Option<Vec<Vec<f32>>>) -> Encoded {
        Encoded { embd, tokens, nx, ny, deepstack }
    }
}

/// Runs the vision transformer and the projector of a `ClipModel` on one device.
pub trait VisionEncoder: Send + Sync {
    /// Short description for logs, e.g. `cpu (4 threads)`.
    fn name(&self) -> String;

    fn encode(&self, image: &Pixels) -> Result<Encoded>;
}
