use jllm_formats::codec::RequantizePolicy;
use jllm_kv::KvDtype;
use jllm_metal::{OpenOptions, Qwen3NextMetalBackend, emu_lock};
use jllm_model::backend::Model;
use jllm_model::gguf::GgufModel;
use std::path::PathBuf;
use std::sync::Arc;

fn emulator_available() -> bool {
    if jllm_metal::metal::available(&OpenOptions::emulator()) {
        true
    } else {
        eprintln!("skip: Metal emulator library is not built");
        false
    }
}

fn fixture(name: &str) -> Option<PathBuf> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/model/gguf").join(name);
    if p.is_file() { Some(p) } else { eprintln!("missing {}", p.display()); None }
}

#[test]
fn qwen3next_smoke() {
    let _g = emu_lock();
    if !emulator_available() {
        return;
    }
    let Some(p) = fixture("tiny-qwen3nextmoe.gguf") else { return };
    let policy = RequantizePolicy::from_property(Some("none")).unwrap();
    let gm = GgufModel::open_with(&p, policy).unwrap();
    let weights = Arc::new(gm.weights().unwrap());
    let opts = OpenOptions::emulator();
    let model = Qwen3NextMetalBackend::new(weights, 64, 16, &opts, KvDtype::F32).unwrap();
    let mut slot = model.new_slot().unwrap();
    let mut logits = vec![0f32; 96];
    model.forward(&mut *slot, &[1, 7, 42], 0, Some(&mut logits)).unwrap();
    let mut ids = Vec::new();
    ids.push(logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32);
    let mut pos = 3;
    for _ in 1..4 {
        model.forward(&mut *slot, &[ids[ids.len() - 1]], pos, Some(&mut logits)).unwrap();
        ids.push(logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32);
        pos += 1;
    }
    eprintln!("qwen3next greedy: {ids:?}");
    assert_eq!(ids, vec![92, 49, 78, 45]);
}

fn load(name: &str) -> Option<(Arc<jllm_model::model_weights::ModelWeights>, jllm_model::arch::Architecture)> {
    let p = fixture(name)?;
    let policy = RequantizePolicy::from_property(Some("none")).unwrap();
    let gm = GgufModel::open_with(&p, policy).unwrap();
    let arch = gm.architecture().clone();
    let weights = Arc::new(gm.weights().unwrap());
    Some((weights, arch))
}

fn greedy<M: Model>(model: &M, vocab: usize, ntok: usize) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let mut slot = model.new_slot().unwrap();
    let mut logits = vec![0f32; vocab];
    let prompt = [1u32, 7, 42];
    model.forward(&mut *slot, &prompt, 0, Some(&mut logits)).unwrap();
    let first = logits.clone();
    let mut ids = vec![0u32; ntok];
    ids[0] = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
    let mut pos = prompt.len();
    for i in 1..ntok {
        model.forward(&mut *slot, &[ids[i - 1]], pos, Some(&mut logits)).unwrap();
        pos += 1;
        ids[i] = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
    }
    (ids, first, logits)
}

#[test]
fn family_smoke_all() {
    let _g = emu_lock();
    if !emulator_available() {
        return;
    }
    let opts = OpenOptions::emulator();
    if let Some((w, arch)) = load("tiny-deepseek_v3.gguf") {
        let m = jllm_metal::MetalBackend::new(w, jllm_metal::MetalOptions::new(64, 16, KvDtype::F32)).unwrap();
        let (ids, first, last) = greedy(&m, arch.core().vocab_size, 4);
        eprintln!("deepseek ids={ids:?} last0={} last1={} last2={} max={} first0={} first1={} firstMax={}", last[0], last[1], last[2], last.iter().fold(0f32,|a,&b|a.max(b.abs())), first[0], first[1], first.iter().fold(0f32,|a,&b|a.max(b.abs())));
        assert_eq!(ids, vec![86, 502, 467, 109]);
    }
    if let Some((w, arch)) = load("tiny-mamba.gguf") {
        let m = jllm_metal::MambaMetalBackend::new(w, 64, 16, &opts).unwrap();
        let (ids, first, last) = greedy(&m, arch.core().vocab_size, 4);
        eprintln!("mamba ids={ids:?} last0={} last1={} last2={} max={} first0={} first1={} firstMax={}", last[0], last[1], last[2], last.iter().fold(0f32,|a,&b|a.max(b.abs())), first[0], first[1], first.iter().fold(0f32,|a,&b|a.max(b.abs())));
        assert_eq!(ids, vec![389, 389, 892, 269]);
    }
    for (name, ids_want) in [
        ("tiny-granite4.gguf", vec![42, 42, 42, 42]),
        ("tiny-metal-jamba.gguf", vec![806, 811, 197, 108]),
        ("tiny-nemotronh.gguf", vec![576, 566, 582, 452]),
    ] {
        let Some((w, arch)) = load(name) else { continue };
        let m = jllm_metal::HybridMetalBackend::new(w, 64, 16, &opts, KvDtype::F32).unwrap();
        let (ids, first, last) = greedy(&m, arch.core().vocab_size, 4);
        eprintln!("{name} ids={ids:?} last0={} last1={} last2={} max={} first0={} first1={} firstMax={}", last[0], last[1], last[2], last.iter().fold(0f32,|a,&b|a.max(b.abs())), first[0], first[1], first.iter().fold(0f32,|a,&b|a.max(b.abs())));
        assert_eq!(ids, ids_want, "{name}");
    }
    if let Some((w, arch)) = load("tiny-qwen35moe.gguf") {
        let m = Qwen3NextMetalBackend::new(w, 64, 16, &opts, KvDtype::F32).unwrap();
        let (ids, _f, last) = greedy(&m, arch.core().vocab_size, 4);
        eprintln!("qwen35moe ids={ids:?} last0={} last1={} last2={}", last[0], last[1], last[2]);
    }
}

#[test]
fn qwen3next_mtp_and_state_smoke() {
    let _g = emu_lock();
    if !emulator_available() {
        return;
    }
    let opts = OpenOptions::emulator();
    let Some((w, arch)) = load("tiny-metal-qwen35-mtp.gguf") else { return };
    let vocab = arch.core().vocab_size;
    let model = Qwen3NextMetalBackend::new(w, 64, 16, &opts, KvDtype::F32).unwrap();
    let mut slot = model.new_slot().unwrap();
    model.enable_mtp(&mut *slot, true).unwrap();
    let mut logits = vec![0f32; vocab];
    model.forward(&mut *slot, &[1, 7, 42], 0, Some(&mut logits)).unwrap();
    let mut ids = Vec::new();
    let mut head = vec![0f32; vocab];
    let mut pos = 3usize;
    for i in 0..5 {
        let next = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        ids.push(next);
        if i + 1 < 5 {
            model.mtp_draft(&mut *slot, next, &mut head).unwrap();
            eprintln!("mtp guess {} logit0={}", head.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0, head[0]);
            model.forward(&mut *slot, &[next], pos, Some(&mut logits)).unwrap();
            pos += 1;
        }
    }
    eprintln!("qwen35-mtp greedy: {ids:?}");
    assert_eq!(ids, vec![24, 24, 55, 85, 35]);

    // save / load / copy / forward_all / rollback on a fresh slot
    let mut s1 = model.new_slot().unwrap();
    let mut s2 = model.new_slot().unwrap();
    let mut all = vec![0f32; 3 * vocab];
    model.forward_all(&mut *s1, &[1, 7, 42], 0, &mut all, vocab).unwrap();
    let mut seq = vec![0f32; vocab];
    let prompt = [1u32, 7, 42];
    for i in 0..3 {
        model.forward(&mut *s2, &prompt[i..=i], i, Some(&mut seq)).unwrap();
        let d = all[i * vocab..(i + 1) * vocab].iter().zip(&seq).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(d < 1e-4, "forward_all row {i} diff {d}");
    }
    let mut state = Vec::new();
    model.save_state(&*s1, 3, &mut state).unwrap();
    model.load_state(&mut *s2, 3, &mut state.as_slice()).unwrap();
    let mut logits2 = vec![0f32; vocab];
    model.forward(&mut *s2, &[9], 3, Some(&mut logits2)).unwrap();
    let mut logits1 = vec![0f32; vocab];
    model.forward(&mut *s1, &[9], 3, Some(&mut logits1)).unwrap();
    let diff = logits1.iter().zip(&logits2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("qwen state save/load diff={diff}");
    assert!(diff < 1e-4);

    // rollback of a two-token verification pass (s1 is at 4 tokens after the token above; restore the 3-token state)
    model.load_state(&mut *s1, 3, &mut state.as_slice()).unwrap();
    model.checkpoint_state(&mut *s1).unwrap();
    let mut two = vec![0f32; 2 * vocab];
    model.forward_all(&mut *s1, &[9, 10], 3, &mut two, vocab).unwrap();
    let _ = two;
    model.rollback_state(&mut *s1, 1).unwrap();
    // a fresh slot with the base state and the first token must agree with the rolled-back state on the next token
    let mut base = model.new_slot().unwrap();
    model.load_state(&mut *base, 3, &mut state.as_slice()).unwrap();
    let mut discarded = vec![0f32; vocab];
    model.forward(&mut *base, &[9], 3, Some(&mut discarded)).unwrap();
    let mut after_rollback = vec![0f32; vocab];
    let mut after_fresh = vec![0f32; vocab];
    model.forward(&mut *s1, &[10], 4, Some(&mut after_rollback)).unwrap();
    model.forward(&mut *base, &[10], 4, Some(&mut after_fresh)).unwrap();
    let diff = after_rollback.iter().zip(&after_fresh).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("qwen rollback next-token diff={diff}");
    assert!(!s1.mtp_ready());
    assert!(diff < 1e-4);
}

fn metal_options(ctx: usize, max_batch: usize, kv: KvDtype) -> jllm_metal::MetalOptions {
    let mut o = jllm_metal::MetalOptions::new(ctx, max_batch, kv);
    o.open = OpenOptions::emulator();
    o
}

#[test]
fn deepseek_batch_cache_and_split_smoke() {
    let _g = emu_lock();
    if !emulator_available() {
        return;
    }
    let Some((w, arch)) = load("tiny-deepseek_v3.gguf") else { return };
    let vocab = arch.core().vocab_size;
    let full = Arc::new(jllm_metal::MetalBackend::new(w.clone(), metal_options(64, 16, KvDtype::F32)).unwrap());
    let mut s = full.new_slot().unwrap();
    let prompt = [1u32, 7, 42];
    let mut base = vec![0f32; vocab];
    full.forward(&mut *s, &prompt, 0, Some(&mut base)).unwrap();

    // F16 cache vs F32
    let f16m = Arc::new(jllm_metal::MetalBackend::new(w.clone(), metal_options(64, 16, KvDtype::F16)).unwrap());
    let mut sf = f16m.new_slot().unwrap();
    let mut lf = vec![0f32; vocab];
    f16m.forward(&mut *sf, &prompt, 0, Some(&mut lf)).unwrap();
    let mut m1 = vec![0f32; vocab];
    full.forward(&mut *s, &[9], 3, Some(&mut m1)).unwrap();
    f16m.forward(&mut *sf, &[9], 3, Some(&mut lf)).unwrap();
    let diff = m1.iter().zip(&lf).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("deepseek f16 vs f32 diff {diff}");
    assert!(diff < 2e-2);
    let id1 = m1.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    let idf = lf.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    assert_eq!(id1, idf);

    // Q8 latent cache
    let q8m = Arc::new(jllm_metal::MetalBackend::new(w.clone(), metal_options(64, 16, KvDtype::Q8)).unwrap());
    assert!(q8m.state_format().is_none());
    let mut sq = q8m.new_slot().unwrap();
    let mut lq = vec![0f32; vocab];
    q8m.forward(&mut *sq, &prompt, 0, Some(&mut lq)).unwrap();
    q8m.forward(&mut *sq, &[9], 3, Some(&mut lq)).unwrap();
    let diff = m1.iter().zip(&lq).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("deepseek q8 vs f32 diff {diff}");
    assert!(diff < 0.3);
    assert_eq!(id1, lq.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0);

    // save / load / copy / state_reader
    let mut saved = Vec::new();
    full.save_state(&*s, 3, &mut saved).unwrap();
    let mut s2 = full.new_slot().unwrap();
    full.load_state(&mut *s2, 3, &mut saved.as_slice()).unwrap();
    let mut l2 = vec![0f32; vocab];
    full.forward(&mut *s2, &[9], 3, Some(&mut l2)).unwrap();
    assert_eq!(m1, l2);
    let mut s3 = full.new_slot().unwrap();
    full.copy_state_from(&mut *s3, &*s, 3).unwrap();
    let mut l3 = vec![0f32; vocab];
    full.forward(&mut *s3, &[9], 3, Some(&mut l3)).unwrap();
    assert_eq!(m1, l3);
    let reader = s.state_reader().expect("MLA state reader");
    let mut out = Vec::new();
    jllm_model::backend::StateReader::write(&*reader, 3, &mut out).unwrap();
    assert_eq!(out, saved);

    // batched decode across two flat MLA slots vs one-by-one
    let mut sa = full.new_slot().unwrap();
    let mut sb = full.new_slot().unwrap();
    let p1 = [1u32, 7, 42];
    let p2 = [3u32, 5, 42, 1, 9];
    full.forward(&mut *sa, &p1, 0, None).unwrap();
    full.forward(&mut *sb, &p2, 0, None).unwrap();
    let mut la = vec![0f32; vocab];
    let mut lb = vec![0f32; vocab];
    {
        let mut rows = [
            jllm_model::backend::BatchRow { slot: &mut *sa, token: 9, pos: 3, logits: &mut la },
            jllm_model::backend::BatchRow { slot: &mut *sb, token: 10, pos: 5, logits: &mut lb },
        ];
        assert!(full.forward_batch(&mut rows).unwrap());
    }
    let mut la_seq = vec![0f32; vocab];
    let mut lb_seq = vec![0f32; vocab];
    let mut sa_seq = full.new_slot().unwrap();
    let mut sb_seq = full.new_slot().unwrap();
    full.forward(&mut *sa_seq, &p1, 0, None).unwrap();
    full.forward(&mut *sb_seq, &p2, 0, None).unwrap();
    full.forward(&mut *sa_seq, &[9], 3, Some(&mut la_seq)).unwrap();
    full.forward(&mut *sb_seq, &[10], 5, Some(&mut lb_seq)).unwrap();
    let da = la.iter().zip(&la_seq).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let db = lb.iter().zip(&lb_seq).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("deepseek batch diffs {da} {db}");
    assert!(da < 2e-3 && db < 2e-3);

    // CPU experts: layer 0 has one cold expert, layer 1 all on CPU
    let experts0 = arch.core().layers;
    let mut cold: Vec<Option<Vec<bool>>> = vec![None; experts0];
    // count from architecture not directly exposed; derive from weights tensor rows / moe_dim
    if let jllm_model::arch::Architecture::Decoder(d) = &arch {
        let mut layers_cold = vec![None; d.layers.len()];
        for (l, spec) in d.layers.iter().enumerate() {
            if let jllm_model::mlp::Mlp::Moe(m) = &spec.mlp {
                layers_cold[l] = Some(vec![l == 1; m.experts]);
                if l == 0 {
                    let mut r = vec![false; m.experts];
                    r[0] = true;
                    layers_cold[l] = Some(r);
                }
            }
        }
        cold = layers_cold;
    }
    let mut opts = metal_options(64, 16, KvDtype::F32);
    opts.split = jllm_metal::MoeSplit::experts(cold, 2, false);
    let splitm = Arc::new(jllm_metal::MetalBackend::new(w.clone(), opts).unwrap());
    let mut ss = splitm.new_slot().unwrap();
    let mut ls = vec![0f32; vocab];
    splitm.forward(&mut *ss, &prompt, 0, Some(&mut ls)).unwrap();
    let mut ls2 = vec![0f32; vocab];
    splitm.forward(&mut *ss, &[9], 3, Some(&mut ls2)).unwrap();
    let diff = m1.iter().zip(&ls2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("deepseek split vs gpu diff {diff}");
    assert!(diff < 5e-3, "split diff {diff}");
    // split batched decode
    let mut sa2 = splitm.new_slot().unwrap();
    let mut sb2 = splitm.new_slot().unwrap();
    splitm.forward(&mut *sa2, &p1, 0, None).unwrap();
    splitm.forward(&mut *sb2, &p2, 0, None).unwrap();
    let mut la2 = vec![0f32; vocab];
    let mut lb2 = vec![0f32; vocab];
    {
        let mut rows = [
            jllm_model::backend::BatchRow { slot: &mut *sa2, token: 9, pos: 3, logits: &mut la2 },
            jllm_model::backend::BatchRow { slot: &mut *sb2, token: 10, pos: 5, logits: &mut lb2 },
        ];
        assert!(splitm.forward_batch(&mut rows).unwrap());
    }
    let da = la2.iter().zip(&la_seq).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(da < 5e-3, "split batch diff {da}");
}

#[test]
fn qwen_hybrid_f16_and_contracts() {
    let _g = emu_lock();
    if !emulator_available() {
        return;
    }
    let opts = OpenOptions::emulator();
    // Qwen3-Next f16 cache matches f32 greedy ids; q8 falls back to f16
    let Some((w, arch)) = load("tiny-qwen3nextmoe.gguf") else { return };
    let vocab = arch.core().vocab_size;
    let m32 = Qwen3NextMetalBackend::new(w.clone(), 64, 16, &opts, KvDtype::F32).unwrap();
    let m16 = Qwen3NextMetalBackend::new(w.clone(), 64, 16, &opts, KvDtype::F16).unwrap();
    let mq8 = Qwen3NextMetalBackend::new(w.clone(), 64, 16, &opts, KvDtype::Q8).unwrap();
    assert_eq!(m16.state_format().unwrap().contains("kv[f16"), true);
    let (ids32, first32, _) = greedy(&m32, vocab, 3);
    let (ids16, first16, _) = greedy(&m16, vocab, 3);
    let (idsq8, firstq8, _) = greedy(&mq8, vocab, 3);
    assert_eq!(ids32, ids16);
    assert_eq!(ids32, idsq8);
    let d16 = first32.iter().zip(&first16).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let dq8 = first32.iter().zip(&firstq8).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("qwen f16 diff {d16}, fallback q8 diff {dq8}");
    assert!(d16 < 0.01 && dq8 < 0.01);

    // copy_state_from across slots
    let mut s1 = m32.new_slot().unwrap();
    let mut s2 = m32.new_slot().unwrap();
    let mut l = vec![0f32; vocab];
    m32.forward(&mut *s1, &[1, 7, 42], 0, Some(&mut l)).unwrap();
    let base = l.clone();
    m32.copy_state_from(&mut *s2, &*s1, 3).unwrap();
    let mut l1 = vec![0f32; vocab];
    let mut l2 = vec![0f32; vocab];
    m32.forward(&mut *s1, &[9], 3, Some(&mut l1)).unwrap();
    m32.forward(&mut *s2, &[9], 3, Some(&mut l2)).unwrap();
    assert_eq!(l1, l2);
    let _ = base;
    // position contract
    let err = m32.forward(&mut *s1, &[9], 3, Some(&mut l1)).unwrap_err().to_string();
    assert!(err.contains("Qwen3-Next state holds 4 tokens"), "{err}");
    // load_state on a fresh slot roundtrip
    drop(m32);

    // Hybrid f16 vs f32
    let Some((w, arch)) = load("tiny-granite4.gguf") else { return };
    let vocab = arch.core().vocab_size;
    let h32 = jllm_metal::HybridMetalBackend::new(w.clone(), 64, 16, &opts, KvDtype::F32).unwrap();
    let h16 = jllm_metal::HybridMetalBackend::new(w.clone(), 64, 16, &opts, KvDtype::F16).unwrap();
    let (i32_, f32_, _) = greedy(&h32, vocab, 3);
    let (i16_, f16_, _) = greedy(&h16, vocab, 3);
    assert_eq!(i32_, i16_);
    let d = f32_.iter().zip(&f16_).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("hybrid f16 diff {d}");
    assert!(d < 0.02);
    let mut slot = h32.new_slot().unwrap();
    let mut l = vec![0f32; vocab];
    h32.forward(&mut *slot, &[1, 7], 0, Some(&mut l)).unwrap();
    let err = h32.forward(&mut *slot, &[42], 3, Some(&mut l)).unwrap_err().to_string();
    assert!(err.contains("the hybrid state holds 2 tokens"), "{err}");
    // reset at position 0 works
    h32.forward(&mut *slot, &[1, 7], 0, Some(&mut l)).unwrap();
}

#[test]
fn mamba_contracts() {
    let _g = emu_lock();
    if !emulator_available() {
        return;
    }
    let opts = OpenOptions::emulator();
    let Some((w, arch)) = load("tiny-mamba.gguf") else { return };
    let vocab = arch.core().vocab_size;
    let model = jllm_metal::MambaMetalBackend::new(w, 64, 16, &opts).unwrap();
    let mut s1 = model.new_slot().unwrap();
    let mut s2 = model.new_slot().unwrap();
    let mut l1 = vec![0f32; vocab];
    let mut l2 = vec![0f32; vocab];
    model.forward(&mut *s1, &[1, 7, 42], 0, Some(&mut l1)).unwrap();
    model.forward(&mut *s2, &[1, 7], 0, None).unwrap();
    let err = model.forward(&mut *s2, &[42], 3, Some(&mut l2)).unwrap_err().to_string();
    assert!(err.contains("Mamba state holds 2 tokens"), "{err}");
    model.forward(&mut *s2, &[1, 7, 42], 0, Some(&mut l2)).unwrap();
    assert_eq!(l1, l2);
    assert!(!model.has_mtp());
}
