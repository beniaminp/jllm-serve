//! Port of `diffusion/VideoCompare.java` (`scripts/diffusion/reference_video.py` outputs):
//! `video_compare BASE_DIR ADAPTER_DIR REF_DIR [cpu|metal] [f16|f32]`.
//!
//! `VideoPipeline`, the AnimateDiff UNet and `VideoEncoder` are work packages D5/D6 and not in this tree; the command
//! line is accepted and the boundary returns `Unsupported(... WP D5)`.
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!("usage: video_compare BASE_DIR ADAPTER_DIR REF_DIR [cpu|metal] [f16|f32]");
        std::process::exit(1);
    }
    let _ = (args.get(3).map(String::as_str).unwrap_or("cpu"), args.get(4).map(String::as_str).unwrap_or("f32"));
    eprintln!("Unsupported: VideoCompare needs VideoPipeline / AnimateDiff UNet / Vae / VideoEncoder — WP D5/D6");
    std::process::exit(1);
}
