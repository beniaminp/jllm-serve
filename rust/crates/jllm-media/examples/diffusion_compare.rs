//! Port of `diffusion/DiffusionCompare.java` (`scripts/diffusion/reference.py` outputs):
//! `diffusion_compare MODEL_DIR REF_DIR [cpu|metal] [f16|f32]`.
//!
//! The diffusion stack (`ClipTokenizer`, `ClipText`, `UNet`, `Vae`, `ImagePipeline`, `Devices`, `Rng`) is work
//! package D1-D4 and not in this tree; the command line is accepted and the boundary returns `Unsupported(... WP D3)`.
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: diffusion_compare MODEL_DIR REF_DIR [cpu|metal] [f16|f32]");
        std::process::exit(1);
    }
    let _ = (args.get(2).map(String::as_str).unwrap_or("cpu"), args.get(3).map(String::as_str).unwrap_or("f32"));
    eprintln!("Unsupported: DiffusionCompare needs ClipTokenizer / ClipText / UNet / Vae / ImagePipeline (Devices, Ops, Rng) — WP D2/D3/D4");
    std::process::exit(1);
}
