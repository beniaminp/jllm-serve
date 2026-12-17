//! Port of `diffusion/WanBench.java`: `wan_bench MODEL_DIR backend precision latent-frames height width`.
//! Needs the Wan 2.1 stack (WP D5), not in this tree yet.
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: wan_bench MODEL_DIR backend precision latent-frames height width");
        std::process::exit(1);
    }
    eprintln!("Unsupported: WanBench needs WanTransformer / WanVae / WanPipeline — WP D5");
    std::process::exit(1);
}
