//! Port of `diffusion/VideoBench.java`: `video_bench BASE_DIR ADAPTER_DIR backend precision steps width height frames
//! reps [guidance [scheduler [outFile]]]`. Needs the video pipeline (WP D5/D6), not in this tree yet.
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: video_bench BASE_DIR ADAPTER_DIR backend precision steps width height frames reps [guidance [scheduler [outFile]]]");
        std::process::exit(1);
    }
    eprintln!("Unsupported: VideoBench needs Devices / VideoPipeline / VideoEncoder — WP D5/D6");
    std::process::exit(1);
}
