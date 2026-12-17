//! Rust acceptance checks for X3 (`MetalBackend`), ported from the Java `GgufBackendsTest` dense checks and the
//! `GgufMetalCheck` kernels. Skipped with a message when the emulator library is absent.

use jllm_base::json;
use jllm_formats::codec::RequantizePolicy;
use jllm_kv::KvDtype;
use jllm_metal::backend::MetalOptions;
use jllm_metal::kernels::KernelConfig;
use jllm_metal::tuner::TunerConfig;
use jllm_metal::{MetalBackend, OpenOptions, emu_lock, find_emulator_library};
use jllm_model::backend::Model;
use jllm_model::gguf::GgufModel;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn setup(tag: &str) -> Option<(std::sync::MutexGuard<'static, ()>, tempfile::TempDir)> {
    if find_emulator_library().is_none() {
        eprintln!("SKIP: libjllm_metal_emu not found (run scripts/build-metal-emu.sh, copy it to rust/fixtures/cache/metal-emu/)");
        return None;
    }
    let g = emu_lock();
    let dir = tempfile::Builder::new().prefix(&format!("jllm-metal-{tag}-")).tempdir().unwrap();
    Some((g, dir))
}

fn tiny_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/golden/tiny")
}

fn load_weights(path: &Path) -> jllm_model::model_weights::ModelWeights {
    let policy = RequantizePolicy::from_property(Some("none")).unwrap();
    let gm = GgufModel::open_with(path, policy).unwrap();
    gm.weights().unwrap()
}

fn options(tag_dir: &Path, ctx: usize, max_batch: usize, kv: KvDtype) -> MetalOptions {
    let mut o = MetalOptions::new(ctx, max_batch, kv);
    o.open = OpenOptions::emulator();
    o.tuner_cache = Some(tag_dir.join("metal-tuning.properties"));
    o.tuner = TunerConfig::default();
    o.kernel = KernelConfig::default();
    if std::env::var("NOREPLAY").is_ok() { o.kernel.replay = false; }
    if let Ok(v) = std::env::var("FLASHMIN") { o.kernel.flash_min_len = v.parse().unwrap(); }
    o
}

fn argmax(l: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in l.iter().enumerate() {
        if v > l[best] {
            best = i;
        }
    }
    best as u32
}

struct Golden {
    prompt: Vec<u32>,
    generated: Vec<u32>,
    top: Vec<(u32, f32)>,
}

fn read_golden(path: &Path) -> Vec<(String, Golden)> {
    let text = std::fs::read_to_string(path).unwrap();
    let v = json::parse(&text).unwrap();
    let prompts = v.get("prompts").and_then(|p| p.as_object()).unwrap();
    prompts
        .iter()
        .map(|(name, p)| {
            let ids = |key: &str| -> Vec<u32> {
                p.get(key).and_then(|a| a.as_array()).unwrap().iter().map(|x| x.as_i64().unwrap() as u32).collect()
            };
            let top = p
                .get("first_top")
                .and_then(|a| a.as_array())
                .unwrap()
                .iter()
                .map(|e| {
                    (
                        e.get("id").and_then(|x| x.as_i64()).unwrap() as u32,
                        e.get("logit").and_then(|x| x.as_f64()).unwrap() as f32,
                    )
                })
                .collect();
            (name.clone(), Golden { prompt: ids("prompt_ids"), generated: ids("generated_ids"), top })
        })
        .collect()
}

fn generate(model: &MetalBackend, prompt: &[u32], n: usize) -> (Vec<f32>, Vec<u32>) {
    let vocab = model.weights().arch.core().vocab_size;
    let mut slot = model.new_slot().unwrap();
    let mut logits = vec![0f32; vocab];
    let mut pos = 0;
    for chunk in prompt.chunks(model.max_batch()) {
        let last = pos + chunk.len() == prompt.len();
        model
            .forward(&mut *slot, chunk, pos, if last { Some(&mut logits[..]) } else { None })
            .unwrap();
        pos += chunk.len();
    }
    let first = logits.clone();
    let mut out = vec![argmax(&logits)];
    for _ in 1..n {
        model.forward(&mut *slot, &[*out.last().unwrap()], pos, Some(&mut logits[..])).unwrap();
        pos += 1;
        out.push(argmax(&logits));
    }
    (first, out)
}

#[test]
fn tiny_qwen3_dense_greedy_matches_golden() {
    let Some((_g, dir)) = setup("dense") else { return };
    for stem in ["tiny-qwen3-q8_0", "tiny-qwen3-q4_0", "tiny-qwen3-f16", "tiny-qwen3-bf16", "tiny-qwen3-q4_1", "tiny-qwen3-q5_0", "tiny-qwen3-q5_1"] {
        let gguf = tiny_dir().join(format!("{stem}.gguf"));
        if !gguf.is_file() {
            eprintln!("SKIP: {} missing", gguf.display());
            continue;
        }
        let golden_path = tiny_dir().join(format!("{stem}.golden.json"));
        let golden = read_golden(&golden_path);
        let weights = Arc::new(load_weights(&gguf));
        let model = MetalBackend::new(weights, options(dir.path(), 64, 40, KvDtype::F32)).unwrap();
        for (name, g) in &golden {
            let (first, ids) = generate(&model, &g.prompt, 8);
            let max_diff = g
                .top
                .iter()
                .map(|(id, b)| (first[*id as usize] - b).abs())
                .fold(0f32, f32::max);
            assert!(max_diff < 0.08, "{stem} {name}: first logits max diff {max_diff} (got {:?}, want {:?})",
                g.top.iter().map(|(id,_)| (id, first[*id as usize])).collect::<Vec<_>>(), g.top);
            assert_eq!(&ids[..8], &g.generated[..8], "{stem} {name}: greedy ids differ");
        }
    }
}


fn build(weights: &Arc<jllm_model::model_weights::ModelWeights>, opts: MetalOptions) -> MetalBackend {
    MetalBackend::new(weights.clone(), opts).unwrap()
}

fn run_logits(model: &MetalBackend, slot: &mut dyn jllm_model::backend::SlotState, tokens: &[u32], pos: usize, vocab: usize, all: bool) -> Vec<f32> {
    if all {
        let mut out = vec![0f32; tokens.len() * vocab];
        model.forward_all(slot, tokens, pos, &mut out, vocab).unwrap();
        out
    } else {
        let mut out = vec![0f32; vocab];
        model.forward(slot, tokens, pos, Some(&mut out)).unwrap();
        out
    }
}

#[test]
fn forward_all_matches_single_steps_and_cpu_matches_metal() {
    let Some((_g, dir)) = setup("fwdall") else { return };
    let gguf = tiny_dir().join("tiny-qwen3-q8_0.gguf");
    if !gguf.is_file() {
        eprintln!("SKIP: tiny fixture missing");
        return;
    }
    let weights = Arc::new(load_weights(&gguf));
    let vocab = weights.arch.core().vocab_size;
    let model = build(&weights, options(dir.path(), 64, 40, KvDtype::F32));
    let prompt = [245u32, 130, 194, 145, 47];
    let six = [2u32, 33, 227, 218, 161, 241];
    let mut a = model.new_slot().unwrap();
    let mut b = model.new_slot().unwrap();
    model.forward(&mut *a, &prompt, 0, None).unwrap();
    model.forward(&mut *b, &prompt, 0, None).unwrap();
    let all = run_logits(&model, &mut *a, &six, 5, vocab, true);
    let mut single = Vec::new();
    for (i, &t) in six.iter().enumerate() {
        single.extend(run_logits(&model, &mut *b, &[t], 5 + i, vocab, false));
    }
    for t in 0..six.len() {
        let x = &all[t * vocab..(t + 1) * vocab];
        let y = &single[t * vocab..(t + 1) * vocab];
        let diff = x.iter().zip(y).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(diff < 0.02, "forward_all row {t}: max diff {diff}");
        assert_eq!(argmax(x), argmax(y));
    }
    // CPU vs Metal greedy ids and logits
    use jllm_cpu::cpu_backend::{CpuModel, CpuOptions};
    let cpu = CpuModel::new(weights.clone(), CpuOptions { ctx: 64, max_batch: 40, threads: 2, kv_dtype: KvDtype::F32, int8: false, deterministic: false }).unwrap();
    let mut cs = cpu.new_slot().unwrap();
    let mut cfirst = vec![0f32; vocab];
    cpu.forward(&mut *cs, &prompt, 0, Some(&mut cfirst)).unwrap();
    let mut ms = model.new_slot().unwrap();
    let mut mfirst = vec![0f32; vocab];
    model.forward(&mut *ms, &prompt, 0, Some(&mut mfirst)).unwrap();
    let mag = cfirst.iter().map(|v| v.abs()).fold(0f32, f32::max);
    let diff = cfirst.iter().zip(&mfirst).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(diff < 1e-3 + 2e-4 * mag, "CPU vs Metal max logit diff {diff}, mag {mag}");
    assert_eq!(argmax(&cfirst), argmax(&mfirst));
}

#[test]
fn flat_state_save_load_copy_prefix_and_reader() {
    let Some((_g, dir)) = setup("state") else { return };
    let gguf = tiny_dir().join("tiny-qwen3-q8_0.gguf");
    if !gguf.is_file() {
        eprintln!("SKIP: tiny fixture missing");
        return;
    }
    let weights = Arc::new(load_weights(&gguf));
    let vocab = weights.arch.core().vocab_size;
    let prompt = [1u32, 7, 42, 99, 13, 5, 250, 8, 77, 31, 600 % vocab as u32, 9];
    for (kv, rot) in [(KvDtype::F32, false), (KvDtype::F16, false), (KvDtype::Q8, false), (KvDtype::Q8, true)] {
        jllm_kv::dtype::set_q8_rotate(rot);
        let model = build(&weights, options(dir.path(), 64, 16, kv));
        let mut a = model.new_slot().unwrap();
        let mut b = model.new_slot().unwrap();
        let mut c = model.new_slot().unwrap();
        let mut d = model.new_slot().unwrap();
        assert!(model.state_format().is_some());
        assert!(model.can_save_while_serving());
        model.forward(&mut *a, &prompt, 0, None).unwrap();
        let mut bytes = Vec::new();
        model.save_state(&*a, prompt.len(), &mut bytes).unwrap();
        model.load_state(&mut *b, prompt.len(), &mut bytes.as_slice()).unwrap();
        model.copy_state_from(&mut *c, &*a, prompt.len()).unwrap();
        let mut want = vec![0f32; vocab];
        let mut got = vec![0f32; vocab];
        model.forward(&mut *a, &[prompt[3]], prompt.len(), Some(&mut want)).unwrap();
        model.forward(&mut *b, &[prompt[3]], prompt.len(), Some(&mut got)).unwrap();
        assert_eq!(want, got, "kv {kv:?} rot {rot}: saved + loaded continues exactly");
        model.forward(&mut *c, &[prompt[3]], prompt.len(), Some(&mut got)).unwrap();
        assert_eq!(want, got, "kv {kv:?} rot {rot}: copied continues exactly");
        let mut bytes2 = Vec::new();
        model.save_state(&*b, prompt.len(), &mut bytes2).unwrap();
        assert_eq!(bytes, bytes2, "a loaded state saves to the same bytes");
        // partial load of the first 7 positions, consuming the whole state stream
        let part = 7;
        let mut cursor: &[u8] = &bytes;
        model.load_state_prefix(&mut *d, part, prompt.len(), &mut cursor).unwrap();
        assert!(cursor.is_empty(), "kv {kv:?} rot {rot}: a partial load consumes the whole state");
        let mut e = model.new_slot().unwrap();
        model.forward(&mut *e, &prompt[..part], 0, None).unwrap();
        let mut wantp = vec![0f32; vocab];
        let mut gotp = vec![0f32; vocab];
        model.forward(&mut *e, &prompt[part..], part, Some(&mut wantp)).unwrap();
        model.forward(&mut *d, &prompt[part..], part, Some(&mut gotp)).unwrap();
        assert_eq!(wantp, gotp, "kv {kv:?} rot {rot}: partial prefix load continues like prefill");
        // state_reader path
        let reader = a.state_reader().expect("flat slot has a state reader");
        let mut rb = Vec::new();
        reader.write(part, &mut rb).unwrap();
        let mut expected = Vec::new();
        model.save_state(&*a, part, &mut expected).unwrap();
        assert_eq!(rb, expected, "state reader writes the saved bytes of the first positions");
    }
    jllm_kv::dtype::set_q8_rotate(false);
}

#[test]
fn streamed_kv_matches_flat_cache() {
    use jllm_kv::{KvTierConfig, Stream as KvStream};
    let Some((_g, dir)) = setup("stream") else { return };
    let gguf = tiny_dir().join("tiny-qwen3-q8_0.gguf");
    if !gguf.is_file() {
        eprintln!("SKIP: tiny fixture missing");
        return;
    }
    let weights = Arc::new(load_weights(&gguf));
    let vocab = weights.arch.core().vocab_size;
    let g = weights.decoder().unwrap().attention().clone();
    let jllm_model::attention::Attention::Gqa(g) = g else { return };
    let ctx = 128;
    let one_layer = 2 * ctx as u64 * KvDtype::F32.row_bytes(g.kv_dim(), g.kv_heads) as u64;
    let prompt: Vec<u32> = (0..ctx).map(|i| ((i * 37 + 11) % 600.min(vocab)) as u32).collect();
    for (tag, host_bytes) in [("host rows", 0u64), ("mapped layers", one_layer)] {
        let flat = build(&weights, options(dir.path(), ctx, 64, KvDtype::F32));
        let mut tier = MetalOptions::new(ctx, 64, KvDtype::F32);
        tier.open = OpenOptions::emulator();
        tier.tuner_cache = Some(dir.path().join("metal-tuning.properties"));
        tier.tier = Some(KvTierConfig::new(0, host_bytes as i64, None, true, false, Some(KvStream::Force), Some(dir.path().join(tag.replace(' ', "-")))).unwrap());
        let stream = build(&weights, tier);
        let mut f = flat.new_slot().unwrap();
        let mut s = stream.new_slot().unwrap();
        let ops: Vec<(usize, usize, bool)> = [(0usize, 20usize), (20, 13), (33, 1), (34, 1), (35, 1), (36, 1), (30, 4), (34, 6), (40, 1), (41, 1), (16, 17), (33, 1), (34, 1), (35, 1), (36, 1), (37, 1)].iter().map(|&(p, n)| (p, n, n == 6)).collect();
        for (pos, n, all) in ops {
            let toks = &prompt[pos..pos + n];
            let lf = run_logits(&flat, &mut *f, toks, pos, vocab, all);
            let ls = run_logits(&stream, &mut *s, toks, pos, vocab, all);
            assert_eq!(lf, ls, "streamed ({tag}) logits differ at pos {pos} n {n}");
        }
        let mut fb = Vec::new();
        let mut sb = Vec::new();
        flat.save_state(&*f, 38, &mut fb).unwrap();
        stream.save_state(&*s, 38, &mut sb).unwrap();
        assert_eq!(fb, sb, "streamed ({tag}) saved bytes differ");
        let sr = s.state_reader().expect("streamed slot has a state reader");
        let mut sr_bytes = Vec::new();
        sr.write(38, &mut sr_bytes).unwrap();
        assert_eq!(sr_bytes, sb, "streamed ({tag}): the state reader writes the saved bytes");
        // flat bytes into a streaming slot and on
        let mut gslot = stream.new_slot().unwrap();
        stream.load_state(&mut *gslot, 38, &mut fb.as_slice()).unwrap();
        let a = run_logits(&stream, &mut *gslot, &prompt[38..39], 38, vocab, false);
        let c = run_logits(&flat, &mut *f, &prompt[38..39], 38, vocab, false);
        assert_eq!(a, c, "streamed ({tag}): a loaded cache continues like the original");
        // flat slot copied from the streamed one
        let mut h = flat.new_slot().unwrap();
        flat.copy_state_from(&mut *h, &*s, 38).unwrap();
        let d = run_logits(&flat, &mut *h, &prompt[38..39], 38, vocab, false);
        assert_eq!(d, c, "a flat slot copied from the streamed one continues like the original");
    }
}

#[test]
fn greedy_pipe_matches_plain_decode() {
    let Some((_g, dir)) = setup("pipe") else { return };
    let gguf = tiny_dir().join("tiny-qwen3-q8_0.gguf");
    if !gguf.is_file() {
        eprintln!("SKIP: tiny fixture missing");
        return;
    }
    let weights = Arc::new(load_weights(&gguf));
    let vocab = weights.arch.core().vocab_size;
    let prompt = [245u32, 130, 194, 145, 47];
    let model = build(&weights, options(dir.path(), 64, 40, KvDtype::F32));
    let mut plain = model.new_slot().unwrap();
    let mut first = vec![0f32; vocab];
    model.forward(&mut *plain, &prompt, 0, Some(&mut first)).unwrap();
    let mut plain_ids = vec![argmax(&first)];
    let mut logits = first.clone();
    for step in 1..8 {
        model.forward(&mut *plain, &[*plain_ids.last().unwrap()], prompt.len() + step - 1, Some(&mut logits)).unwrap();
        plain_ids.push(argmax(&logits));
    }
    // proper usage: prefill prompt with forward, then decode through the pipe
    let mut pslot = model.new_slot().unwrap();
    model.forward(&mut *pslot, &prompt, 0, None).unwrap();
    let mut pipe = model.greedy_pipe(&mut *pslot, vocab).unwrap();
    let mut ids = Vec::new();
    pipe.submit(Some(plain_ids[0]), prompt.len()).unwrap();
    for step in 0..7 {
        let t = pipe.next().unwrap();
        ids.push(t);
        if step < 6 {
            pipe.submit(None, prompt.len() + step + 1).unwrap();
        }
    }
    assert!(pipe.pending() == 0);
    let _ = pipe.drain();
    // plain_ids[0] was produced by prefill logits, which is the argmax of position prompt.len()-1; the pipe reads the
    // argmax of the last explicit prompt token first only when fed that token with the ring. Compare the 7 decode
    // tokens with plain ids[1..8] (plain_ids[1] is the first token decoded at pos len).
    assert_eq!(&ids[..7], &plain_ids[1..8], "pipelined greedy tokens differ from plain decode");
    assert_eq!(argmax(&first), plain_ids[0]);
}

#[test]
fn paged_save_snapshot_copy_and_zero_cost_prefix() {
    let Some((_g, dir)) = setup("paged") else { return };
    let gguf = tiny_dir().join("tiny-qwen3-q8_0.gguf");
    if !gguf.is_file() {
        eprintln!("SKIP: tiny fixture missing");
        return;
    }
    let weights = Arc::new(load_weights(&gguf));
    let vocab = weights.arch.core().vocab_size;
    for kv in [KvDtype::F32, KvDtype::F16, KvDtype::Q8] {
        let pool = MetalBackend::new_kv_pool(&weights, 128, 4, kv, 16, 0, &OpenOptions::emulator(), None).unwrap().expect("pool");
        let mut opts = options(dir.path(), 128, 64, kv);
        opts.pool = Some(pool.clone());
        let model = Arc::new(build(&weights, opts));
        let prompt = [1u32, 7, 42, 99, 13, 5, 250, 8, 77, 31, 60, 9];
        let mut a = model.new_slot().unwrap();
        let mut b = model.new_slot().unwrap();
        let mut c = model.new_slot().unwrap();
        let mut logits = vec![0f32; vocab];
        model.forward(&mut *a, &prompt, 0, Some(&mut logits)).unwrap();
        let mut bytes = Vec::new();
        model.save_state(&*a, prompt.len(), &mut bytes).unwrap();
        model.load_state(&mut *b, prompt.len(), &mut bytes.as_slice()).unwrap();
        model.copy_state_from(&mut *c, &*a, prompt.len()).unwrap();
        let snap = model.snapshot_state(&mut *a, prompt.len()).unwrap().expect("paged snapshot");
        let mut sb = Vec::new();
        snap.write(&mut sb).unwrap();
        assert_eq!(bytes, sb, "kv {kv}: paged snapshot bytes equal saveState");
        let mut want = vec![0f32; vocab];
        let mut got = vec![0f32; vocab];
        model.forward(&mut *a, &[prompt[3]], prompt.len(), Some(&mut want)).unwrap();
        model.forward(&mut *b, &[prompt[3]], prompt.len(), Some(&mut got)).unwrap();
        assert_eq!(want, got, "kv {kv}: paged load continues exactly");
        model.forward(&mut *c, &[prompt[3]], prompt.len(), Some(&mut got)).unwrap();
        assert_eq!(want, got, "kv {kv}: paged copy continues exactly");
        let mut bytes2 = Vec::new();
        model.save_state(&*b, prompt.len(), &mut bytes2).unwrap();
        assert_eq!(bytes, bytes2, "kv {kv}: paged loaded state saves to the same bytes");
        // partial paged load
        let part = 7;
        let mut d = model.new_slot().unwrap();
        model.load_state_prefix(&mut *d, part, prompt.len(), &mut bytes.as_slice()).unwrap();
        let mut e = model.new_slot().unwrap();
        model.forward(&mut *e, &prompt[..part], 0, None).unwrap();
        let mut wp = vec![0f32; vocab];
        let mut gp = vec![0f32; vocab];
        model.forward(&mut *e, &prompt[part..], part, Some(&mut wp)).unwrap();
        model.forward(&mut *d, &prompt[part..], part, Some(&mut gp)).unwrap();
        assert_eq!(wp, gp, "kv {kv}: paged partial load continues like prefill");
    }
}

#[test]
fn batched_and_mixed_passes_match_alone() {
    let Some((_g, dir)) = setup("batch") else { return };
    let gguf = tiny_dir().join("tiny-qwen3-q8_0.gguf");
    if !gguf.is_file() {
        eprintln!("SKIP: tiny fixture missing");
        return;
    }
    let weights = Arc::new(load_weights(&gguf));
    let vocab = weights.arch.core().vocab_size;
    let pool = MetalBackend::new_kv_pool(&weights, 128, 6, KvDtype::F32, 16, 0, &OpenOptions::emulator(), None).unwrap().unwrap();
    let mut opts = options(dir.path(), 128, 96, KvDtype::F32);
    opts.pool = Some(pool);
    let model = Arc::new(build(&weights, opts));
    let toks: Vec<Vec<u32>> = (0..3)
        .map(|i| (0..80).map(|j| ((j * 37 + 11 * (i + 1) + i * j * 5) % vocab.min(600)) as u32).collect())
        .collect();
    let lens = [32usize, 12, 9];
    // alone: prefills and two decode steps
    let mut alone_prefill = Vec::new();
    let mut alone_decode = Vec::new();
    for i in 0..3 {
        let mut sl = model.new_slot().unwrap();
        let n = lens[i];
        alone_prefill.push(run_logits(&model, &mut *sl, &toks[i][..n], 0, vocab, false));
        let mut dec = Vec::new();
        for pos in n..n + 2 {
            dec.push(run_logits(&model, &mut *sl, &toks[i][pos..pos + 1], pos, vocab, false));
        }
        alone_decode.push(dec);
    }
    // mixed: the three prefills in one pass, then three single-token segments in another pass
    let mut s0 = model.new_slot().unwrap();
    let mut s1 = model.new_slot().unwrap();
    let mut s2 = model.new_slot().unwrap();
    let mut p0 = vec![0f32; vocab];
    let mut p1 = vec![0f32; vocab];
    let mut p2 = vec![0f32; vocab];
    {
        let mut segs = vec![
            jllm_model::backend::Segment { slot: &mut *s0, tokens: &toks[0][..32], pos: 0, logits: jllm_model::backend::SegmentLogits::Last(&mut p0) },
            jllm_model::backend::Segment { slot: &mut *s1, tokens: &toks[1][..12], pos: 0, logits: jllm_model::backend::SegmentLogits::Last(&mut p1) },
            jllm_model::backend::Segment { slot: &mut *s2, tokens: &toks[2][..9], pos: 0, logits: jllm_model::backend::SegmentLogits::Last(&mut p2) },
        ];
        assert!(model.forward_mixed(&mut segs).unwrap(), "mixed prefill accepted");
    }
    for (i, got) in [&p0, &p1, &p2].iter().enumerate() {
        let want = alone_prefill[i].as_slice();
        let scale = want.iter().map(|v| v.abs()).fold(0f32, f32::max);
        let diff = want.iter().zip(got.iter()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(diff <= 1e-4 * scale + 1e-5, "mixed prefill conversation {i}: max diff {diff} (bound {})", 1e-4 * scale + 1e-5);
        assert_eq!(argmax(want), argmax(got), "mixed prefill conversation {i}: argmax");
    }
    // batched decode on copies of the prefilled slots, against single forward on the prefilled slots
    let mut c0 = model.new_slot().unwrap();
    let mut c1 = model.new_slot().unwrap();
    let mut c2 = model.new_slot().unwrap();
    model.copy_state_from(&mut *c0, &*s0, 32).unwrap();
    model.copy_state_from(&mut *c1, &*s1, 12).unwrap();
    model.copy_state_from(&mut *c2, &*s2, 9).unwrap();
    let mut b0 = vec![0f32; vocab];
    let mut b1 = vec![0f32; vocab];
    let mut b2 = vec![0f32; vocab];
    {
        let mut rows = vec![
            jllm_model::backend::BatchRow { slot: &mut *s0, token: toks[0][32], pos: 32, logits: &mut b0 },
            jllm_model::backend::BatchRow { slot: &mut *s1, token: toks[1][12], pos: 12, logits: &mut b1 },
            jllm_model::backend::BatchRow { slot: &mut *s2, token: toks[2][9], pos: 9, logits: &mut b2 },
        ];
        assert!(model.forward_batch(&mut rows).unwrap(), "batched decode accepted");
    }
    let singles = [
        run_logits(&model, &mut *c0, &[toks[0][32]], 32, vocab, false),
        run_logits(&model, &mut *c1, &[toks[1][12]], 12, vocab, false),
        run_logits(&model, &mut *c2, &[toks[2][9]], 9, vocab, false),
    ];
    for (i, got) in [&b0, &b1, &b2].iter().enumerate() {
        let want = singles[i].as_slice();
        let scale = want.iter().map(|v| v.abs()).fold(0f32, f32::max);
        let diff = want.iter().zip(got.iter()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(diff <= 1e-4 * scale + 1e-5, "batched decode {i}: max diff {diff}");
        assert_eq!(argmax(want), argmax(got));
        // and the decode agrees with the alone script's first decode token
        assert_eq!(argmax(want), argmax(&alone_decode[i][0]));
    }
}

#[test]
fn embeddings_and_rope_positions() {
    let Some((_g, dir)) = setup("embeds") else { return };
    let gguf = tiny_dir().join("tiny-qwen3-q8_0.gguf");
    if !gguf.is_file() {
        eprintln!("SKIP: tiny fixture missing");
        return;
    }
    let weights = Arc::new(load_weights(&gguf));
    let vocab = weights.arch.core().vocab_size;
    let dim = weights.arch.core().dim;
    let model = build(&weights, options(dir.path(), 64, 16, KvDtype::F32));
    let prompt = [245u32, 130, 194, 145, 47];
    let mut embeds = vec![0f32; prompt.len() * dim];
    for (t, &tok) in prompt.iter().enumerate() {
        weights.embed.dequantize_row(tok as usize, &mut embeds[t * dim..(t + 1) * dim]);
    }
    let mut a = model.new_slot().unwrap();
    let mut b = model.new_slot().unwrap();
    let mut la = vec![0f32; vocab];
    let mut lb = vec![0f32; vocab];
    model.forward(&mut *a, &prompt, 0, Some(&mut la)).unwrap();
    model.forward_embeds(&mut *b, &embeds, prompt.len(), 0, None, Some(&mut lb)).unwrap();
    let diff = la.iter().zip(&lb).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    assert!(diff < 1e-4, "forward_embeds differs from tokens: {diff}");
    // setRopePositions: plain None is accepted and resets custom flag
    let mut slot = model.new_slot().unwrap();
    assert!(model.set_rope_positions(&mut *slot, 0, None).unwrap());
    assert!(!slot.rope_positions_custom());
}


#[test]
fn cross_cpu_metal_state() {
    let Some((_g, dir)) = setup("cross") else { return };
    let gguf = tiny_dir().join("tiny-qwen3-q8_0.gguf");
    if !gguf.is_file() {
        eprintln!("SKIP: tiny fixture missing");
        return;
    }
    let weights = Arc::new(load_weights(&gguf));
    let vocab = weights.arch.core().vocab_size;
    let prompt = [245u32, 130, 194, 145, 47, 7, 42, 99, 13, 5, 250, 8];
    use jllm_cpu::cpu_backend::{CpuModel, CpuOptions};
    for (dt, rot) in [(KvDtype::F32, false), (KvDtype::F16, false), (KvDtype::Q8, false), (KvDtype::Q8, true)] {
        jllm_kv::dtype::set_q8_rotate(rot);
        let cpu = CpuModel::new(weights.clone(), CpuOptions { ctx: 64, max_batch: 16, threads: 2, kv_dtype: dt, int8: false, deterministic: false }).unwrap();
        let gpu = build(&weights, options(dir.path(), 64, 16, dt));
        assert_eq!(cpu.state_format(), gpu.state_format(), "{dt:?} rot {rot}: state formats differ");
        let mut cs = cpu.new_slot().unwrap();
        let mut gs = gpu.new_slot().unwrap();
        cpu.forward(&mut *cs, &prompt, 0, None).unwrap();
        let mut bytes = Vec::new();
        cpu.save_state(&*cs, prompt.len(), &mut bytes).unwrap();
        gpu.load_state(&mut *gs, prompt.len(), &mut bytes.as_slice()).unwrap();
        let mut again = Vec::new();
        gpu.save_state(&*gs, prompt.len(), &mut again).unwrap();
        assert_eq!(bytes, again, "{dt:?} rot {rot}: a CPU state saved again by Metal is not the same bytes");
        let next = [prompt[5]];
        let mut lc = vec![0f32; vocab];
        let mut lg = vec![0f32; vocab];
        cpu.forward(&mut *cs, &next, prompt.len(), Some(&mut lc)).unwrap();
        gpu.forward(&mut *gs, &next, prompt.len(), Some(&mut lg)).unwrap();
        let scale = lc.iter().map(|v| v.abs()).fold(0f32, f32::max);
        let diff = lc.iter().zip(&lg).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(diff <= 1e-3 * scale + 1e-4, "{dt:?} rot {rot}: CPU state continued on Metal max diff {diff}");
        // and back: Metal saves, CPU loads
        let mut c2 = cpu.new_slot().unwrap();
        cpu.load_state(&mut *c2, prompt.len(), &mut again.as_slice()).unwrap();
        let mut lc2 = vec![0f32; vocab];
        cpu.forward(&mut *c2, &next, prompt.len(), Some(&mut lc2)).unwrap();
        let diff = lc2.iter().zip(&lc).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(diff <= 1e-6, "{dt:?} rot {rot}: Metal state continued on CPU max diff {diff}");
    }
    jllm_kv::dtype::set_q8_rotate(false);
}
