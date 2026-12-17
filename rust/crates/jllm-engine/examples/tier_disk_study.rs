//! Port of `TierDiskStudy.java`: accuracy of the on-disk KV block formats (docs/26 §26.5).
//!
//! `tier_disk_study <model dir> [f16|f32]` — a 700-token conversation of Qwen3-0.6B is computed, every block is pushed
//! to the files in native / q8 / q4, a fresh slot adopts it back, and the next logits and 48 greedy tokens are
//! compared with the flat cache.
#![allow(clippy::needless_range_loop, clippy::manual_inspect)]
use jllm_base::Settings;
use jllm_engine::loader::ModelLoader;
use std::path::Path;

fn text(e: &jllm_engine::engine::Engine, mut from: usize, n: usize) -> Vec<i32> {
    let mut sb = String::new();
    while sb.len() < n * 8 {
        sb.push_str(&format!("item {from} of the list, "));
        from += 1;
    }
    let mut ids = e.tokenizer().encode(&sb);
    ids.truncate(n);
    ids
}

fn softmax(l: &[f32]) -> Vec<f64> {
    let m = l.iter().fold(f64::NEG_INFINITY, |a, &v| a.max(v as f64));
    let mut s = 0f64;
    let mut p = vec![0f64; l.len()];
    for i in 0..l.len() {
        p[i] = ((l[i] as f64) - m).exp();
        s += p[i];
    }
    for x in &mut p {
        *x /= s;
    }
    p
}

fn greedy(b: &mut jllm_engine::engine::SlotBackend, l: &[f32], n: usize, vocab: usize) -> Result<Vec<i32>, String> {
    let mut cur = l[..vocab].to_vec();
    let mut out = vec![0i32; 48];
    for i in 0..48 {
        let mut best = 0usize;
        for j in 1..vocab {
            if cur[j] > cur[best] {
                best = j;
            }
        }
        out[i] = best as i32;
        b.forward(&[best as u32], n + i, Some(&mut cur)).map_err(|e| e.to_string())?;
    }
    Ok(out)
}

fn load(dir: &Path, dt: &str, extra: &[String]) -> Result<jllm_engine::loader::Loaded, String> {
    let parent = std::path::absolute(dir)
        .map_err(|e| e.to_string())?
        .parent()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut args: Vec<String> = vec![
        "--backend".into(),
        "cpu".into(),
        "--model.dir".into(),
        parent,
        "--backend.ctx".into(),
        "1024".into(),
        "--engine.speculative".into(),
        "off".into(),
        "--backend.cpu.int8-activations".into(),
        "false".into(),
        "--backend.threads".into(),
        "4".into(),
        "--backend.kv-dtype".into(),
        dt.to_string(),
    ];
    args.extend(extra.iter().cloned());
    let st = Settings::load(&args).map_err(|e| e.to_string())?;
    let hub = ModelLoader::hub(&st).map_err(|e| e.to_string())?;
    let name = dir.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    ModelLoader::load_slots(&st, &hub, &name, 1).map_err(|e| e.to_string())
}

struct TierOut {
    per_block: u64,
    out: Vec<f32>,
    mine: Vec<i32>,
    got: usize,
}

fn remove_dir(p: &Path) {
    if let Ok(rd) = std::fs::read_dir(p) {
        for e in rd.flatten() {
            let x = e.path();
            if x.is_dir() {
                remove_dir(&x);
            } else {
                let _ = std::fs::remove_file(x);
            }
        }
    }
    let _ = std::fs::remove_dir(p);
}

fn main() {
    if let Err(e) = run() {
        eprintln!("tier_disk_study: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = Path::new(args.first().ok_or("usage: tier_disk_study <model dir> [f16|f32]")?);
    let dt = args.get(1).map(String::as_str).unwrap_or("f16").to_string();
    let n = 700usize;
    println!("format | bytes per block | vs native | max |dlogit| | KL(flat||tier) | greedy tokens equal of 48 | first top-1 diff");
    let flat = load(dir, &dt, &[])?;
    let ids = text(flat.engine(), 0, n);
    let vocab = flat.weights().arch.core().vocab_size;
    let (ref_logits, expect) = flat
        .engine()
        .with_backend(|b| -> Result<(Vec<f32>, Vec<i32>), String> {
            let mut rf = vec![0f32; vocab];
            let mut pos = 0;
            while pos < n {
                let c = 64usize.min(n - pos);
                let toks: Vec<u32> = ids[pos..pos + c].iter().map(|&x| x as u32).collect();
                b.forward(&toks, pos, Some(&mut rf)).map_err(|e| e.to_string())?;
                pos += c;
            }
            let expect = greedy(b, &rf, n, vocab)?;
            Ok((rf, expect))
        })
        .map_err(|e| e.to_string())??;
    let mut native_bytes = 0u64;
    for fmt in ["native", "q8", "q4"] {
        let tmp = std::env::temp_dir().join(format!("tierdisk-{}-{}", std::process::id(), fmt));
        std::fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;
        let extra: Vec<String> = vec![
            "--backend.kv-tier".into(),
            "true".into(),
            "--backend.kv-host-mb".into(),
            "0".into(),
            "--backend.kv-disk-format".into(),
            fmt.into(),
            "--backend.kv-tier-dir".into(),
            tmp.to_string_lossy().into_owned(),
            "--backend.kv-stream".into(),
            "off".into(),
        ];
        let r = (|| -> Result<TierOut, String> {
            let t = load(dir, &dt, &extra)?;
            let te = t.engine();
            te.with_backend(|b| -> Result<TierOut, String> {
                let mut tmpl = vec![0f32; vocab];
                let mut pos = 0;
                while pos < n {
                    let c = 64usize.min(n - pos);
                    let toks: Vec<u32> = ids[pos..pos + c].iter().map(|&x| x as u32).collect();
                    b.forward(&toks, pos, Some(&mut tmpl)).map_err(|e| e.to_string())?;
                    pos += c;
                }
                let (per_block, got) = b.with_slot_mut(|slot| -> Result<(u64, usize), String> {
                    let seq = slot
                        .kv_sequence_mut()
                        .and_then(|s| s.as_paged_mut())
                        .ok_or("no paged KV sequence on this backend (WP C6b/C7)")?;
                    seq.publish(&ids, n);
                    seq.clear();
                    let pool = seq.pool().clone();
                    pool.evict_all_cached();
                    let s = pool.stats();
                    let per_block = if s.spill_files > 0 { s.spill_bytes / s.spill_files as u64 } else { 0 };
                    let found = seq.match_prefix(&ids, n - 1);
                    let got = seq.adopt(&ids, found);
                    Ok((per_block, got))
                })?;
                let mut out = vec![0f32; vocab];
                for off in (got..n).step_by(64) {
                    let c = 64usize.min(n - off);
                    let toks: Vec<u32> = ids[off..off + c].iter().map(|&x| x as u32).collect();
                    if off + c == n {
                        b.forward(&toks, off, Some(&mut out)).map_err(|e| e.to_string())?;
                    } else {
                        b.forward(&toks, off, None).map_err(|e| e.to_string())?;
                    }
                }
                let mine = greedy(b, &out, n, vocab)?;
                Ok(TierOut { per_block, out, mine, got })
            })
            .map_err(|e| e.to_string())?
        })();
        let done = r.map_err(|e| {
            remove_dir(&tmp);
            e
        })?;
        remove_dir(&tmp);
        if fmt == "native" {
            native_bytes = done.per_block;
        }
        let maxd = (0..vocab).fold(0f64, |m, i| m.max((done.out[i] - ref_logits[i]).abs() as f64));
        let p = softmax(&ref_logits[..vocab]);
        let q = softmax(&done.out[..vocab]);
        let mut kl = 0f64;
        let mut maxd_check = 0f64;
        for i in 0..vocab {
            if p[i] > 1e-12 {
                kl += p[i] * (p[i] / q[i].max(1e-300)).ln();
            }
            maxd_check = maxd_check.max((done.out[i] - ref_logits[i]).abs() as f64);
        }
        let _ = maxd_check;
        let same = done.mine.iter().zip(&expect).filter(|(a, b)| a == b).count();
        let first = done.mine.iter().zip(&expect).position(|(a, b)| a != b);
        println!(
            "{} | {} | {:.2} | {:.4} | {:.6} | {} of {} | {}  (adopted {} tokens)",
            fmt,
            done.per_block,
            if native_bytes > 0 { done.per_block as f64 / native_bytes as f64 } else { 1.0 },
            maxd,
            kl,
            same,
            expect.len(),
            first.map_or("none".to_string(), |v| v.to_string()),
            done.got
        );
    }
    Ok(())
}
