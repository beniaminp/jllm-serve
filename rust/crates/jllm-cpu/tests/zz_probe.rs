use std::sync::Arc;
use jllm_cpu::matmul::CpuMatmul;
use jllm_cpu::pool::ThreadPool;
use jllm_model::gguf::GgufModel;
use jllm_model::weights::AttnWeights;
#[test]
#[ignore = "reviewer probe of matmul formats on the real Qwen3-0.6B file; needs fixtures/cache/models"]
fn probe() {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/cache/models/Qwen3-0.6B-Q8_0.gguf");
    let gm = GgufModel::open(&p).unwrap();
    let w = gm.weights().unwrap();
    use jllm_model::weights::MlpWeights;
    let lw = w.decoder_layer(0);
    let AttnWeights::Gqa(g) = &lw.attn else { panic!() };
    let MlpWeights::Dense(d) = &lw.mlp else { panic!() };
    let ts = [("wq", &g.wq), ("wo", &lw.wo), ("gate_up", &d.gate_up), ("down", &d.down), ("head", &w.lm_head)];
    for (name, wq) in ts {
        eprintln!("{name} {:?} {}x{}", wq.qtype(), wq.rows(), wq.cols());
        let x: Vec<f32> = (0..wq.cols()).map(|i| (((i * 37 % 101) as i32 - 50) as f32) / 17.0).collect();
        for int8 in [true, false] {
            let mut mm = CpuMatmul::new(Arc::new(ThreadPool::new(1)), int8, false);
            let mut out = vec![0f32; wq.rows()];
            mm.mul(wq, &x, &mut out, 1, false);
            let s: f64 = out.iter().map(|v| v.abs() as f64).sum();
            eprintln!("  {} {} {} sumabs {}", if int8 { "int8" } else { "f32 " }, out[0], out[out.len() - 1], s);
        }
    }
}
