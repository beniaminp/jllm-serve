//! Port of `diffusion/LatentPreview.java`: a free preview of a latent image. The four latent channels are linearly
//! related to colour to a good first approximation, so a 4×3 matrix turns the denoiser's estimate into a small RGB
//! picture (one pixel per latent pixel, an 8th of the final size) without running the VAE. Coefficients are the
//! commonly used least-squares fits for SD 1.x / 2.x and SDXL.

#![forbid(unsafe_code)]

use jllm_base::Result;

use super::imaging::Image;
use crate::javamath::round_f32;

const SD: [[f32; 3]; 4] = [
    [0.298, 0.207, 0.208],
    [0.187, 0.286, 0.173],
    [-0.158, 0.189, 0.264],
    [-0.184, -0.271, -0.473],
];
const XL: [[f32; 3]; 4] = [
    [0.3651, 0.4232, 0.4341],
    [-0.2533, -0.0042, 0.1068],
    [0.1076, 0.1111, -0.0362],
    [-0.3165, -0.2492, -0.2188],
];

/// Renders latents `[lh, lw, c]` to a small RGB picture.
pub fn render(x0: &[f32], lh: usize, lw: usize, xl: bool) -> Result<Image> {
    let m = if xl { XL } else { SD };
    let c = x0.len() / (lh * lw);
    let mut rgb = vec![0u8; lh * lw * 3];
    for p in 0..lh * lw {
        for k in 0..3 {
            let mut v = 0f32;
            for ch in 0..4.min(c) {
                v += x0[p * c + ch] * m[ch][k];
            }
            v = (v + 1f32) / 2f32;
            let q = round_f32(v * 255f32).clamp(0, 255) as u8;
            rgb[p * 3 + k] = q;
        }
    }
    Image::new(lw, lh, rgb)
}
