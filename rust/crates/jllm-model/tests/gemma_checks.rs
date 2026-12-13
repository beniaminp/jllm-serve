//! Port of `GemmaChecks.java` (the parts that need no model): the scalar math against hand-computed values and the config
//! parsing against the real Hub configs of unsloth/gemma-2-2b-it, gemma-3-1b-it, gemma-3-4b-it and google/gemma-4-12b-it.
//! The math half is also in the unit tests of `gemma_math`; the configs are the ones of `GemmaChecks.configs()` with the
//! same assertions.

use jllm_model::attention::Gqa;
use jllm_model::mlp::{Activation, Mlp};
use jllm_model::rope::inv_freq_of;
use jllm_model::{Architecture, Decoder, Norms, Scaling, gemma_math};

fn cfg(json: &str) -> Architecture {
    Architecture::parse_text(json).unwrap_or_else(|e| panic!("{e}"))
}

fn decoder(a: &Architecture) -> &Decoder {
    a.as_decoder().expect("a decoder")
}

fn gqa(a: &Architecture, l: usize) -> &Gqa {
    decoder(a).layers[l].attn.as_gqa().expect("grouped-query attention")
}

fn rope(a: &Architecture) -> &jllm_model::RopeTable {
    &decoder(a).rope_tables[0]
}

#[test]
fn math() {
    // gelu_pytorch_tanh by hand for x = 1: u = 0.7978845608 * 1.044715 = 0.8335696, tanh(u) = 0.6823837, 0.5 * 1.6823837
    assert!((gemma_math::gelu_tanh(1.0) - 0.8411919).abs() < 1e-5);
    assert!((gemma_math::gelu_tanh(-1.0) + 0.1588081).abs() < 1e-5);
    assert!((gemma_math::gelu_tanh(3.0) - 2.9963627).abs() < 1e-5);
    assert!(gemma_math::gelu_tanh(0.0) == 0.0 && (gemma_math::gelu_tanh(10.0) - 10.0).abs() < 1e-6);
    // 50 * tanh(100 / 50) = 50 * 0.96402758 = 48.201379; small inputs pass through; cap 0 = off
    assert!((gemma_math::softcap(100.0, 50.0) - 48.201379).abs() < 1e-4);
    assert!((gemma_math::softcap(0.5, 50.0) - 0.49998333).abs() < 1e-6 && gemma_math::softcap(7.0, 0.0) == 7.0);
    // RMSNorm with gain (1 + w): mean(x^2) = 7.5, rsqrt = 0.36514837, gain = [1 1.5 0.5 2]
    let y = gemma_math::rmsnorm(&[1.0, 2.0, 3.0, 4.0], &gemma_math::fold_norm_gain(&[0.0, 0.5, -0.5, 1.0]), 0.0);
    for (a, b) in y.iter().zip([0.36514837, 1.0954451, 0.5477226, 2.921187]) {
        assert!((a - b).abs() < 1e-6);
    }
    assert_eq!(gemma_math::fold_norm_gain(&[0.0, -1.0, 0.25])[1], 0.0);
}

#[test]
fn gemma2_2b() {
    let g2 = cfg(r#"{"architectures":["Gemma2ForCausalLM"],"attention_bias":false,"attn_logit_softcapping":50.0,
        "bos_token_id":2,"eos_token_id":[1,107],"final_logit_softcapping":30.0,"head_dim":256,
        "hidden_act":"gelu_pytorch_tanh","hidden_activation":"gelu_pytorch_tanh","hidden_size":2304,
        "intermediate_size":9216,"max_position_embeddings":8192,"model_type":"gemma2",
        "num_attention_heads":8,"num_hidden_layers":26,"num_key_value_heads":4,
        "query_pre_attn_scalar":256,"rms_norm_eps":1e-06,"rope_theta":10000.0,"sliding_window":4096,
        "torch_dtype":"bfloat16","vocab_size":256000}"#);
    let l0 = &decoder(&g2).layers[0];
    assert!(g2.core().model_type == "gemma2" && !gqa(&g2, 0).qk_norm && l0.norms == Norms::SandwichGemma && g2.core().norm_plus_one);
    assert!(matches!(&l0.mlp, Mlp::Dense(d) if d.act == Activation::GeluTanh));
    assert!(g2.core().tied_embeddings, "gemma2 ties embeddings although the config omits the key");
    assert!(gqa(&g2, 0).softcap == 50.0 && g2.core().final_softcap == 30.0 && gqa(&g2, 0).scale == 0.0625);
    assert!(gqa(&g2, 0).window == 4096 && gqa(&g2, 1).window == 0 && gqa(&g2, 24).window == 4096 && gqa(&g2, 25).window == 0);
    assert!(decoder(&g2).rope_tables.len() == 1 && gqa(&g2, 0).rope_table == 0 && g2.core().embed_scale == 48.0);
    assert!(g2.core().eos_token_ids == [1, 107] && gqa(&g2, 0).head_dim == 256 && g2.core().vocab_size == 256000);
}

#[test]
fn gemma3_1b_and_4b() {
    let g3 = cfg(r#"{"architectures":["Gemma3ForCausalLM"],"attention_bias":false,"attn_logit_softcapping":null,
        "bos_token_id":2,"eos_token_id":106,"final_logit_softcapping":null,"head_dim":256,
        "hidden_activation":"gelu_pytorch_tanh","hidden_size":1152,"intermediate_size":6912,
        "max_position_embeddings":32768,"model_type":"gemma3_text","num_attention_heads":4,
        "num_hidden_layers":26,"num_key_value_heads":1,"query_pre_attn_scalar":256,"rms_norm_eps":1e-06,
        "rope_local_base_freq":10000,"rope_scaling":null,"rope_theta":1000000,"sliding_window":512,
        "sliding_window_pattern":6,"torch_dtype":"bfloat16","vocab_size":262144}"#);
    assert!(gqa(&g3, 0).qk_norm && gqa(&g3, 0).softcap == 0.0 && g3.core().final_softcap == 0.0);
    assert!(rope(&g3).scaling == Scaling::None && rope(&g3).theta == 1e6 && g3.core().vocab_size == 262144);
    assert!(decoder(&g3).rope_tables.len() == 2 && decoder(&g3).rope_tables[1].theta == 1e4);
    for l in 0..26 {
        let global = l % 6 == 5;
        assert_eq!(gqa(&g3, l).window, if global { 0 } else { 512 });
        assert_eq!(gqa(&g3, l).rope_table == 1, !global);
    }
    // sqrt(1152) = 33.941 rounds to 34.0 in bfloat16 (8 significant bits), as transformers' normalizer does
    assert_eq!(g3.core().embed_scale, 34.0);

    // unsloth/gemma-3-4b-it: multimodal wrapper, decoder settings in text_config
    let g4 = cfg(r#"{"architectures":["Gemma3ForConditionalGeneration"],"boi_token_index":255999,"bos_token_id":2,
        "eoi_token_index":256000,"eos_token_id":106,"image_token_index":262144,"mm_tokens_per_image":256,
        "model_type":"gemma3","pad_token_id":0,
        "text_config":{"attention_bias":false,"attn_logit_softcapping":null,"head_dim":256,
          "hidden_activation":"gelu_pytorch_tanh","hidden_size":2560,"intermediate_size":10240,
          "max_position_embeddings":131072,"model_type":"gemma3_text","num_attention_heads":8,
          "num_hidden_layers":34,"num_key_value_heads":4,"query_pre_attn_scalar":256,"rms_norm_eps":1e-06,
          "rope_local_base_freq":10000.0,"rope_scaling":{"factor":8.0,"rope_type":"linear"},
          "rope_theta":1000000.0,"sliding_window":1024,"sliding_window_pattern":6,
          "torch_dtype":"bfloat16","vocab_size":262208},
        "torch_dtype":"bfloat16","vision_config":{"hidden_size":1152,"model_type":"siglip_vision_model"}}"#);
    let c = g4.core();
    assert!(c.model_type == "gemma3_text" && c.dim == 2560 && c.layers == 34 && c.vocab_size == 262208);
    assert!(gqa(&g4, 0).window == 1024 && gqa(&g4, 5).window == 0 && gqa(&g4, 33).window == 1024);
    assert!(c.bos_token_id == 2 && c.eos_token_ids == [106]);
    assert!(matches!(&rope(&g4).scaling, Scaling::Linear { factor } if *factor == 8.0));
    assert!(gqa(&g4, 0).rope_table == 1 && gqa(&g4, 5).rope_table == 0 && decoder(&g4).rope_tables[1].scaling == Scaling::None);
}

#[test]
fn gemma3_transformers5_spelling() {
    // layer_types and rope_parameters keyed by layer type
    let g5 = cfg(r#"{"architectures":["Gemma3ForCausalLM"],"model_type":"gemma3_text","hidden_size":64,
        "intermediate_size":128,"num_hidden_layers":4,"num_attention_heads":2,"num_key_value_heads":1,
        "head_dim":32,"vocab_size":100,"sliding_window":8,"bos_token_id":2,"eos_token_id":[1,106],
        "layer_types":["sliding_attention","full_attention","full_attention","sliding_attention"],
        "rope_parameters":{"full_attention":{"rope_type":"linear","factor":4.0,"rope_theta":1000000.0},
                           "sliding_attention":{"rope_type":"default","rope_theta":10000.0}}}"#);
    assert!(gqa(&g5, 0).window == 8 && gqa(&g5, 1).window == 0 && gqa(&g5, 2).window == 0 && gqa(&g5, 3).window == 8);
    assert!(rope(&g5).theta == 1e6 && matches!(&rope(&g5).scaling, Scaling::Linear { factor } if *factor == 4.0));
    assert_eq!(gqa(&g5, 3).rope_table, 1);
}

#[test]
fn gemma4_12b() {
    let mut types = vec!["sliding_attention"; 48];
    for i in (5..48).step_by(6) {
        types[i] = "full_attention";
    }
    let json = format!(
        r#"{{"architectures":["Gemma4UnifiedForConditionalGeneration"],"bos_token_id":2,"eos_token_id":[1,106],
        "model_type":"gemma4_unified","tie_word_embeddings":true,"dtype":"bfloat16",
        "text_config":{{"attention_bias":false,"attention_k_eq_v":true,"bos_token_id":2,"eos_token_id":1,
          "final_logit_softcapping":30.0,"global_head_dim":512,"head_dim":256,
          "hidden_activation":"gelu_pytorch_tanh","hidden_size":3840,"hidden_size_per_layer_input":0,
          "intermediate_size":15360,"max_position_embeddings":262144,
          "model_type":"gemma4_unified_text","num_attention_heads":16,
          "num_global_key_value_heads":1,"num_hidden_layers":48,"num_key_value_heads":8,
          "num_kv_shared_layers":0,"rms_norm_eps":1e-6,"layer_types":{},
          "rope_parameters":{{"full_attention":{{"partial_rotary_factor":0.25,"rope_theta":1000000.0,"rope_type":"proportional"}},
                             "sliding_attention":{{"rope_theta":10000.0,"rope_type":"default"}}}},
          "sliding_window":1024,"tie_word_embeddings":true,"vocab_size":262144,"vocab_size_per_layer_input":262144}}}}"#,
        serde_like(&types)
    );
    let g6 = cfg(&json);
    let c = g6.core();
    assert!(c.model_type == "gemma4_unified_text" && c.dim == 3840 && c.layers == 48 && c.vocab_size == 262144);
    assert!(!c.norm_plus_one && c.tied_embeddings && c.final_softcap == 30.0 && c.embed_scale == 62.0, "bf16(sqrt(3840)) = 62, plain norms");
    assert_eq!(c.eos_token_ids, [1, 106], "the wrapper's eos list is kept");
    // 5 local : 1 full, ending full
    for l in 0..48 {
        let global = l % 6 == 5;
        assert_eq!(gqa(&g6, l).window, if global { 0 } else { 1024 });
        assert_eq!(gqa(&g6, l).rope_table == 1, !global);
    }
    let l0 = gqa(&g6, 0);
    assert!(l0.head_dim == 256 && l0.kv_heads == 8 && l0.qk_norm && !l0.k_eq_v && l0.v_norm && l0.scale == 1.0 && l0.softcap == 0.0);
    let l5 = gqa(&g6, 5);
    assert!(l5.head_dim == 512 && l5.kv_heads == 1 && l5.k_eq_v && l5.v_norm);
    let t = &decoder(&g6).rope_tables;
    assert!(t.len() == 2 && t[0].rotary_dim == 512 && t[0].active_pairs == 64 && t[0].theta == 1e6);
    assert!(t[1].rotary_dim == 256 && t[1].active_pairs == 128 && t[1].theta == 1e4);
    assert!(!decoder(&g6).uniform_shape());
    let inv = inv_freq_of(&t[0], 16);
    assert!(inv.len() == 256 && inv[0] == 1.0 && inv[63] > 0.0 && inv[64] == 0.0 && inv[255] == 0.0, "64 live pairs, then the unrotated tail");
}

/// A JSON array of strings.
fn serde_like(v: &[&str]) -> String {
    format!("[{}]", v.iter().map(|s| format!("\"{s}\"")).collect::<Vec<_>>().join(","))
}
