//! Port of `diffusion/DiffusionBench.java`: `diffusion_bench MODEL_DIR [backend] [precision] [steps] [width] [height]
//! [reps] [guidance]`. Needs the diffusion stack (WP D1-D4), not in this tree yet.
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: diffusion_bench MODEL_DIR backend precision steps width height reps [guidance]");
        std::process::exit(1);
    }
    eprintln!("Unsupported: DiffusionBench needs Devices / ImagePipeline / UNet / Vae — WP D1/D3/D4");
    std::process::exit(1);
}
