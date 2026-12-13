//! The parts of `ArchSmoke.java` and `ArchRefCheck.java` that need only the parsed configuration (the rest compares
//! backends and the transformers reference, packages C6 / X3 / M3): which families `ArchSmoke` can run (the
//! `quantizable` rule), and what `ArchRefCheck`'s long-context families (gpt-oss, Llama 4) must have parsed to so that the
//! sliding window, the chunks and the sinks are exercised, plus the per-family structure the smoke test relies on.
//! The inputs are the configs `scripts/make-tiny-model.py` writes (`fixtures/model/arch/tiny-*.json`).

use jllm_model::attention::Attention;
use jllm_model::hybrid::Mixer;
use jllm_model::mlp::{Mlp, Router};
use jllm_model::{Architecture, Decoder, Pairing, Scaling};
use std::path::PathBuf;

fn load(name: &str) -> Architecture {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/model/arch").join(format!("{name}.json"));
    Architecture::parse_text(&std::fs::read_to_string(&p).unwrap()).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn decoder(a: &Architecture) -> &Decoder {
    a.as_decoder().expect("decoder")
}

#[test]
fn every_tiny_family_is_quantizable_as_arch_smoke_requires() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/model/arch");
    let mut n = 0;
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        let name = p.file_stem().unwrap().to_string_lossy().to_string();
        if name.starts_with("tiny-") && p.extension().is_some_and(|x| x == "json") {
            let a = load(&name);
            // all tiny widths are multiples of the 32-wide quantization block; so ArchSmoke skips none of them
            assert!(a.quantizable(), "{name}: {a}");
            n += 1;
        }
    }
    assert!(n >= 30, "{n} tiny configs");
    // a width that is not: ArchSmoke prints "skipped"
    assert!(!load("hub-mamba-auto-rank").quantizable()); // dim 100
    assert!(load("hub-llama31-8b").quantizable());
}

#[test]
fn gptoss_exercises_window_sinks_and_yarn() {
    let a = load("tiny-gptoss");
    let d = decoder(&a);
    let w: Vec<i32> = d.layers.iter().map(|s| s.attn.as_gqa().unwrap().window).collect();
    assert_eq!(w, [4, 0, 4, 0], "sliding window on layers 0 and 2, full attention on 1 and 3");
    assert!(d.layers.iter().all(|s| s.attn.as_gqa().unwrap().sinks && s.attn.as_gqa().unwrap().bias && s.attn.out_bias()));
    assert!(matches!(&d.rope_tables[0].scaling, Scaling::Yarn { truncate: false, original_max_positions: 16, .. }));
    let Mlp::Moe(m) = &d.layers[0].mlp else { panic!("moe") };
    assert!(m.experts == 8 && m.top_k == 2 && m.moe_dim == 64 && m.spec.clamped() && m.spec.clamp_limit == 3.0 && m.spec.bias && m.spec.interleaved);
    assert_eq!(m.router, Router::TopLogits { sigmoid: false, bias: true });
}

#[test]
fn llama4_exercises_chunks_nope_and_temperature() {
    for name in ["tiny-llama4", "tiny-llama4mix"] {
        let a = load(name);
        let d = decoder(&a);
        let g = |l: usize| d.layers[l].attn.as_gqa().unwrap().clone();
        // chunked attention (chunk 8) on 3 of 4, a NoPE layer (the 4th) with temperature tuning (floor 8) and no L2 norm
        assert_eq!([g(0).chunk, g(1).chunk, g(2).chunk, g(3).chunk], [8, 8, 8, 0], "{name}");
        assert!(g(0).l2_norm && !g(3).l2_norm && g(3).temp_floor == 8 && g(0).temp_floor == 0);
        assert_eq!(d.rope_tables.len(), 2, "a rotated table and the identity table of the NoPE layer");
        assert_eq!(d.rope_tables[0].pairing, Pairing::Interleaved);
        assert_eq!(d.rope_tables[1].scaling, Scaling::Identity);
        assert_eq!(g(3).rope_table, 1);
        assert!(matches!(d.rope_tables[0].scaling, Scaling::Llama3 { .. }));
    }
    // llama4mix alternates dense and MoE layers (interleave_moe_layer_step 2)
    let mix = load("tiny-llama4mix");
    let kinds: Vec<bool> = decoder(&mix).layers.iter().map(|s| matches!(s.mlp, Mlp::Moe(_))).collect();
    assert_eq!(kinds, [false, true, false, true]);
    // the wrapper layout is unwrapped
    assert_eq!(mix.core().architecture, "Llama4ForConditionalGeneration");
}

#[test]
fn hybrid_and_state_space_families_have_the_documented_layout() {
    let Architecture::Hybrid(g) = load("tiny-granite") else { panic!() };
    let mixers: Vec<Mixer> = g.layers.iter().map(|l| l.mixer).collect();
    assert_eq!(mixers, [Mixer::Mamba2, Mixer::Mamba2, Mixer::Attention, Mixer::Mamba2, Mixer::Attention]);
    assert_eq!((g.attention_layers(), g.kind_index(3), g.kind_index(4)), (2, 2, 1));
    assert!(matches!(g.rope.as_ref().unwrap().scaling, Scaling::Identity), "attention without RoPE");

    let Architecture::Hybrid(n) = load("tiny-nemotronh") else { panic!() };
    let pattern: String = n.layers.iter().map(|l| match l.mixer { Mixer::Mamba2 => 'M', Mixer::Attention => '*', Mixer::None => '-', Mixer::Mamba1 => 'J' }).collect();
    assert_eq!(pattern, "M-M*-M");

    let Architecture::Hybrid(j) = load("tiny-jamba") else { panic!() };
    let mixers: Vec<Mixer> = j.layers.iter().map(|l| l.mixer).collect();
    assert_eq!(mixers, [Mixer::Mamba1, Mixer::Mamba1, Mixer::Attention, Mixer::Mamba1]);
    let moe: Vec<bool> = j.layers.iter().map(|l| matches!(l.ffn, Some(Mlp::Moe(_)))).collect();
    assert_eq!(moe, [false, true, false, true]);

    let Architecture::Qwen3Next(q) = load("tiny-qwen3next") else { panic!() };
    assert_eq!(q.full_attention, [false, true, false, true]);
    assert_eq!((q.full_layers(), q.linear_layers(), q.kind_index(3)), (2, 2, 1));
    assert!(matches!(q.mlps[0], Mlp::Dense(_)) && matches!(q.mlps[1], Mlp::Moe(_)), "layer 0 dense through mlp_only_layers");
    let Architecture::Qwen3Next(q2) = load("tiny-qwen3next2") else { panic!() };
    assert_eq!(q2.full_attention, [false, false, true, false, false], "explicit layer_types");
    assert!(q2.delta_net.key_dim != q2.delta_net.value_dim && q2.core.tied_embeddings);

    let Architecture::Mamba(m) = load("tiny-mamba") else { panic!() };
    assert_eq!((m.d_inner, m.d_state, m.d_conv, m.dt_rank), (128, 16, 4, 4), "dt_rank 'auto' = ceil(64 / 16)");
}

#[test]
fn deepseek_variants() {
    for (name, q_lora, sigmoid) in [("tiny-deepseek_v2", 0, false), ("tiny-deepseek_v2q", 64, false), ("tiny-deepseek_v3", 64, true)] {
        let a = load(name);
        let d = decoder(&a);
        let Attention::Mla(m) = d.attention() else { panic!("{name}") };
        assert_eq!((m.q_lora_rank, m.nope, m.rope, m.v_dim), (q_lora, 32, 32, 32), "{name}");
        assert!(d.uniform_shape());
        assert_eq!(d.rope_tables[0].pairing, Pairing::Interleaved);
        assert!(matches!(d.rope_tables[0].scaling, Scaling::Yarn { .. }), "{name}: YaRN on the rotary slice");
        let moes: Vec<&Mlp> = d.layers.iter().map(|s| &s.mlp).filter(|m| matches!(m, Mlp::Moe(_))).collect();
        assert!(!moes.is_empty() && moes.len() < d.layers.len(), "{name}: a dense prefix then MoE layers");
        let Mlp::Moe(moe) = moes[0] else { unreachable!() };
        assert!(matches!(&moe.router, Router::DeepSeek(r) if r.sigmoid == sigmoid), "{name}");
        assert!(moe.shared.is_some());
    }
}

#[test]
fn phi3_glm_and_gemma_switches() {
    let p = load("tiny-phi3");
    let d = decoder(&p);
    let Scaling::LongRope { original_max_positions, .. } = &d.rope_tables[0].scaling else { panic!("longrope") };
    assert_eq!(*original_max_positions, 32);
    assert_eq!(d.rope_tables[0].rotary_dim, 24, "partial_rotary_factor 0.75 of 32");
    assert!(d.layers.iter().all(|s| s.attn.as_gqa().unwrap().window == 6));
    assert_eq!(load("tiny-glm4").core().model_type, "glm4");
    assert_eq!(decoder(&load("tiny-glm4")).layers[0].norms, jllm_model::Norms::SandwichGlm4);
    assert_eq!(decoder(&load("tiny-glm")).rope_tables[0].pairing, Pairing::Interleaved);
    // gemma4's full layers have the wider head, K = V
    let g4 = load("tiny-gemma4");
    let d = decoder(&g4);
    assert!(!d.uniform_shape());
    let hd: Vec<usize> = d.layers.iter().map(|s| s.attn.head_dim()).collect();
    assert_eq!(hd, [32, 32, 32, 32, 32, 64]);
    assert!(d.layers[5].attn.as_gqa().unwrap().k_eq_v);
}

#[test]
fn gguf_flags_select_the_variants() {
    // jllm_gguf_interleaved_rope: llama's table pairs 2i with 2i + 1
    let l = load("hub-llama-gguf-interleaved");
    assert_eq!(decoder(&l).rope_tables[0].pairing, Pairing::Interleaved);
    assert!(decoder(&l).layers[0].attn.out_bias(), "attention_bias=true biases q, k, v and o_proj for llama");
    // jllm_gguf_tiled_value_heads: Qwen3.5
    let Architecture::Qwen3Next(q) = load("hub-qwen35-gguf-tiled-mrope") else { panic!() };
    assert!(q.delta_net.tiled && q.core.model_type == "qwen3_5");
    assert_eq!(q.rope.mrope, [6, 5, 5]);
    assert!(q.rope.mrope_interleaved);
    // jllm_gguf_grouped_ssm_norm: Granite 4
    let Architecture::Hybrid(h) = load("hub-granite4-rope-gguf") else { panic!() };
    assert_eq!(h.mamba2.as_ref().unwrap().norm_groups, 2);
    assert_eq!(h.rope.as_ref().unwrap().pairing, Pairing::Interleaved);
}
