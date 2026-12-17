//! Port of `vision/VisionDump.java`: `vision_dump MMPROJ_GGUF IMAGE OUT_DIR`.
//!
//! The vision encoder (`ClipModel`, `Mmproj`, `VisionContext`) is work package V2/V3 and not in this tree; the command
//! line is accepted and the boundary returns `Unsupported(... WP V2)`.
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!("usage: vision_dump MMPROJ_GGUF IMAGE OUT_DIR");
        std::process::exit(1);
    }
    eprintln!("Unsupported: VisionDump needs ClipModel / Mmproj / VisionContext — WP V2/V3");
    std::process::exit(1);
}
