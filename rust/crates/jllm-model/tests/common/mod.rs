//! The line format of the Java differential harness (`Dump.java`, kept out of the repo) written from the Rust types.
#![allow(dead_code)]

use jllm_model::attention::{Attention, Gqa};
use jllm_model::hybrid::Mixer;
use jllm_model::mlp::{Mlp, Router};
use jllm_model::rope::{self, Rope, RopeTable};
use jllm_model::{Architecture, Core, Scaling};
use std::fmt::Write;

pub fn f(v: f32) -> String {
    format!("f{:08x}", v.to_bits())
}
pub fn d(v: f64) -> String {
    format!("d{:016x}", v.to_bits())
}

fn list<T: ToString>(v: &[T]) -> String {
    format!("[{}]", v.iter().map(T::to_string).collect::<Vec<_>>().join(", "))
}

fn scaling(s: &Scaling) -> String {
    match s {
        Scaling::None => "none".into(),
        Scaling::Identity => "identity".into(),
        Scaling::Linear { factor } => format!("linear({})", d(*factor)),
        Scaling::Llama3 { factor, low_freq_factor, high_freq_factor, original_max_positions } => {
            format!("llama3({},{},{},{})", d(*factor), d(*low_freq_factor), d(*high_freq_factor), original_max_positions)
        }
        Scaling::LongRope { factor, original_max_positions, short_factor, long_factor, attention_factor } => {
            let mut b = format!("longrope({},{},short[", d(*factor), original_max_positions);
            for x in short_factor {
                write!(b, "{} ", d(*x)).unwrap();
            }
            b.push_str("],long[");
            for x in long_factor {
                write!(b, "{} ", d(*x)).unwrap();
            }
            write!(b, "],{})", d(*attention_factor)).unwrap();
            b
        }
        Scaling::Yarn { factor, original_max_positions, beta_fast, beta_slow, mscale, mscale_all_dim, attention_factor, truncate } => format!(
            "yarn({},{},{},{},{},{},{},{})",
            d(*factor),
            original_max_positions,
            d(*beta_fast),
            d(*beta_slow),
            d(*mscale),
            d(*mscale_all_dim),
            d(*attention_factor),
            truncate
        ),
    }
}

fn table(t: &RopeTable) -> String {
    format!(
        "rope dim={} theta={} scaling={} pairing={} mrope={} mropeInterleaved={} activePairs={}",
        t.rotary_dim,
        d(t.theta),
        scaling(&t.scaling),
        t.pairing.name(),
        list(&t.mrope),
        t.mrope_interleaved,
        t.active_pairs
    )
}

fn rope_values(t: &RopeTable, out: &mut Vec<String>) {
    let half = t.rotary_dim / 2;
    for ctx in [64usize, 131072] {
        let inv = rope::inv_freq_of(t, ctx);
        let mut b = format!("  invfreq ctx={ctx} amp={}:", d(rope::amplitude(&t.scaling)));
        for x in inv {
            write!(b, " {}", &d(x)[1..]).unwrap();
        }
        out.push(b);
    }
    let r = Rope::new(t, 8);
    for p in 0..8 {
        let mut b = format!("  cossin pos={p}:");
        for i in 0..half {
            write!(b, " {:08x}/{:08x}", r.cos[p * half + i].to_bits(), r.sin[p * half + i].to_bits()).unwrap();
        }
        out.push(b);
    }
    let ctx = 131072;
    let mut c = vec![0f32; 2 * half];
    let mut s = vec![0f32; 2 * half];
    Rope::rows(t, ctx, ctx - 2, None, &mut c, &mut s);
    for p in 0..2 {
        let mut b = format!("  cossin pos={}:", ctx - 2 + p);
        for i in 0..half {
            write!(b, " {:08x}/{:08x}", c[p * half + i].to_bits(), s[p * half + i].to_bits()).unwrap();
        }
        out.push(b);
    }
}

fn gqa(g: &Gqa) -> String {
    format!(
        "gqa heads={} kv={} hd={} window={} rope={} qkNorm={} bias={} outBias={} scale={} softcap={} sinks={} chunk={} l2={} tempFloor={} tempScale={} kEqV={} vNorm={} qDim={} kvDim={} outDim={} special={} first(0)={} first(1000)={} temp(10)={} temp(100000)={} forCtx(64)={} forCtx(4096)={}/{}",
        g.heads, g.kv_heads, g.head_dim, g.window, g.rope_table, g.qk_norm, g.bias, g.out_bias, f(g.scale), f(g.softcap), g.sinks, g.chunk, g.l2_norm,
        g.temp_floor, f(g.temp_scale), g.k_eq_v, g.v_norm, g.q_dim(), g.kv_dim(), g.out_dim(), g.special(), g.first_key(0), g.first_key(1000),
        f(g.temp_factor(10)), f(g.temp_factor(100000)), g.for_context(64) == *g, g.for_context(4096).chunk, g.for_context(4096).temp_floor
    )
}

fn attn(a: &Attention) -> String {
    match a {
        Attention::Gqa(g) => gqa(g),
        Attention::Mla(m) => format!(
            "mla heads={} qLora={} kvLora={} nope={} rope={} v={} table={} scale={} qk={} latent={} qDim={} outDim={}",
            m.heads, m.q_lora_rank, m.kv_lora_rank, m.nope, m.rope, m.v_dim, m.rope_table, f(m.scale), m.qk_dim(), m.latent_dim(), a.q_dim(), a.out_dim()
        ),
    }
}

fn router(r: &Router) -> String {
    match r {
        Router::Softmax => "softmax".into(),
        Router::TopLogits { sigmoid, bias } => format!("toplogits(sigmoid={sigmoid},bias={bias})"),
        Router::DeepSeek(ds) => format!(
            "deepseek(sigmoid={},{},{},{},{},scaleAlways={},groups={},bias={})",
            ds.sigmoid, ds.top_k.name(), ds.n_group, ds.topk_group, d(ds.routed_scale), ds.scale_always, ds.has_groups(), ds.has_bias()
        ),
    }
}

fn mlp(m: Option<&Mlp>) -> String {
    match m {
        None => "none".into(),
        Some(Mlp::Dense(dn)) => format!("dense({},{},gated={})", dn.hidden, dn.act.name(), dn.act.gated()),
        Some(Mlp::Moe(e)) => format!(
            "moe(experts={},topK={},moeDim={},normTopK={},router={},shared={},spec=({},{},{},{},{},clamped={},special={}))",
            e.experts, e.top_k, e.moe_dim, e.norm_top_k, router(&e.router),
            mlp(e.shared.map(Mlp::Dense).as_ref()),
            f(e.spec.clamp_limit), f(e.spec.alpha), e.spec.bias, e.spec.weight_input, e.spec.interleaved, e.spec.clamped(), e.spec.special()
        ),
    }
}

fn core(c: &Core, out: &mut Vec<String>) {
    out.push(format!(
        "core architecture={} modelType={} dim={} layers={} vocab={} normEps={} tied={} bos={} eos={} maxPos={} embedScale={} finalSoftcap={} normPlusOne={}",
        c.architecture, c.model_type, c.dim, c.layers, c.vocab_size, f(c.norm_eps), c.tied_embeddings, c.bos_token_id, list(&c.eos_token_ids), c.max_positions,
        f(c.embed_scale), f(c.final_softcap), c.norm_plus_one
    ));
    out.push(format!("description {}", c.description));
}

/// The lines of the Java dump for a parsed architecture.
pub fn dump(a: &Architecture) -> Vec<String> {
    let mut o: Vec<String> = Vec::new();
    match a {
        Architecture::Decoder(dec) => {
            o.push("kind decoder".into());
            core(&dec.core, &mut o);
            o.push(format!(
                "uniformShape={} maxMlpDim={} anyMoe={} maxExperts={} maxTopK={} maxMoeDim={}",
                dec.uniform_shape(), dec.max_mlp_dim(), dec.any_moe(), dec.max_experts(), dec.max_top_k(), dec.max_moe_dim()
            ));
            o.push(format!("tables {}", dec.rope_tables.len()));
            for (t, tab) in dec.rope_tables.iter().enumerate() {
                o.push(format!("table {t} uses={} {}", dec.uses_rope_table(t), table(tab)));
                rope_values(tab, &mut o);
            }
            for (l, s) in dec.layers.iter().enumerate() {
                o.push(format!(
                    "layer {l} {} mlp={} norms={} ffnNorm={} postAttn={} postMlp={} post={}",
                    attn(&s.attn), mlp(Some(&s.mlp)), s.norms.name(), s.norms.ffn_norm(),
                    s.norms.post_attn_norm().unwrap_or("null"), s.norms.post_mlp_norm().unwrap_or("null"), s.norms.post()
                ));
            }
        }
        Architecture::Mamba(m) => {
            o.push("kind mamba".into());
            core(&m.core, &mut o);
            o.push(format!("dState={} dConv={} dtRank={} dInner={} convBias={}", m.d_state, m.d_conv, m.dt_rank, m.d_inner, m.conv_bias));
        }
        Architecture::Qwen3Next(q) => {
            o.push("kind qwen3next".into());
            core(&q.core, &mut o);
            o.push(format!(
                "full={} fullLayers={} linearLayers={} anyMoe={} maxExperts={} maxTopK={} maxMoeDim={} maxMlpDim={}",
                list(&q.full_attention), q.full_layers(), q.linear_layers(), q.any_moe(), q.max_experts(), q.max_top_k(), q.max_moe_dim(), q.max_mlp_dim()
            ));
            let mut k = String::from("kindIndex");
            for l in 0..q.core.layers {
                write!(k, " {}{}", q.kind_index(l), if q.is_full(l) { 'F' } else { 'L' }).unwrap();
            }
            o.push(k);
            let dn = &q.delta_net;
            o.push(format!(
                "deltanet keyHeads={} valueHeads={} keyDim={} valueDim={} conv={} tiled={} group={} keyWidth={} valueWidth={} convDim={} projDim={} stateSize={} convStateSize={} keyHeadOf(5)={} keyHeadOf(dn.valueHeads-1)={}",
                dn.key_heads, dn.value_heads, dn.key_dim, dn.value_dim, dn.conv_kernel, dn.tiled, dn.group(), dn.key_width(), dn.value_width(), dn.conv_dim(),
                dn.proj_dim(), dn.state_size(), dn.conv_state_size(), dn.key_head_of(5), dn.key_head_of(dn.value_heads - 1)
            ));
            o.push(format!("attention {}", gqa(&q.attention)));
            o.push(table(&q.rope));
            rope_values(&q.rope, &mut o);
            for (l, m) in q.mlps.iter().enumerate() {
                o.push(format!("mlp {l} {}", mlp(Some(m))));
            }
        }
        Architecture::Hybrid(h) => {
            o.push("kind hybrid".into());
            core(&h.core, &mut o);
            o.push(format!(
                "logitsDivisor={} attentionLayers={} anyMoe={} maxExperts={} maxTopK={} maxMoeDim={} maxMlpDim={} maxMixerWidth={} counts={}/{}/{}/{}",
                f(h.logits_divisor), h.attention_layers(), h.any_moe(), h.max_experts(), h.max_top_k(), h.max_moe_dim(), h.max_mlp_dim(), h.max_mixer_width(),
                h.count(Mixer::Attention), h.count(Mixer::Mamba2), h.count(Mixer::Mamba1), h.count(Mixer::None)
            ));
            o.push(format!("attention {}", h.attention.as_ref().map_or("none".to_string(), gqa)));
            match &h.rope {
                Some(r) => {
                    o.push(table(r));
                    rope_values(r, &mut o);
                }
                None => o.push("rope none".into()),
            }
            o.push(format!(
                "mamba2 {}",
                h.mamba2.as_ref().map_or("none".to_string(), |m| format!(
                    "{} {} {} {} {} {} {} {} {} dInner={} convDim={} projDim={} convState={} ssmState={}",
                    m.heads, m.head_dim, m.groups, m.state, m.conv_kernel, m.norm_groups, f(m.dt_min), f(m.dt_max), f(m.norm_eps), m.d_inner(), m.conv_dim(),
                    m.proj_dim(), m.conv_state_size(), m.ssm_state_size()
                ))
            ));
            o.push(format!(
                "mamba1 {}",
                h.mamba1.as_ref().map_or("none".to_string(), |m| format!(
                    "{} {} {} {} {} convState={} ssmState={}",
                    m.d_inner, m.state, m.conv_kernel, m.dt_rank, f(m.norm_eps), m.conv_state_size(), m.ssm_state_size()
                ))
            ));
            for (l, la) in h.layers.iter().enumerate() {
                o.push(format!("layer {l} mixer={} kindIndex={} ffn={} residual={}", la.mixer.name(), h.kind_index(l), mlp(la.ffn.as_ref()), f(la.residual)));
            }
        }
    }
    o.push(format!("toString {a}"));
    o
}
pub mod gguf_writer;
