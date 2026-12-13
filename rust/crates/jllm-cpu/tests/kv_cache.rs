//! Port of `SmokeTest.kvCacheAttention`, the cache parts of `KvStateTest` and of `LongContextTest`.
#![allow(clippy::needless_range_loop)]
//!
//! * the tiled prefill attention against the one-token decode path (bit-identical here: one source, one order) and against
//!   a float64 reference on the stored (rounded / quantized / rotated) rows, for f32, f16, q8 (plain and rotated keys) and
//!   q4 (without and with a recent window of 5, so that rows of one tile read different keys exactly), with and without a
//!   sliding window, soft cap, chunked attention and sinks, for five head sizes (including 20, which is not whole vectors,
//!   and 24, whose q4 falls back to q8);
//! * saved, copied and partially loaded caches continue with exactly the original output (stream and seekable source);
//! * a million positions through the slabs of `CpuKvStorage`: byte offsets beyond 2^32.

mod common;
use common::*;
use jllm_cpu::ThreadPool;
use jllm_cpu::kv::{AttnOpts, CpuKvStorage, HeadShape, KvCache, attention_decode, attention_tiled};
use jllm_formats::halves::{f16_to_f32, f32_to_f16};
use jllm_kv::{KvDtype, KvStorage, q4};
use std::io::Cursor;

fn gauss_vec(rng: &mut Rng, n: usize, mul: f32) -> Vec<f32> {
    (0..n).map(|_| rng.gauss() * mul).collect()
}

/// The values a cache of type `dtype` gives back for `x` (rows of heads of `hd` values), checking the documented error
/// bounds: f16 rounding, q8 within `max|x| / 254`, q4 within half a step `max|x| / 15`.
fn stored(dtype: KvDtype, x: &[f32], hd: usize) -> Vec<f32> {
    let mut r = vec![0f32; x.len()];
    if dtype == KvDtype::Q4 {
        let g = q4::GROUP;
        let (mut nib, mut sc) = (vec![0u8; g / 2], [0u16; 1]);
        for o in (0..x.len()).step_by(g) {
            q4::quantize(x, o, g, &mut nib, 0, &mut sc, 0);
            q4::dequantize(&nib, 0, &sc, 0, g, &mut r, o);
            let max = x[o..o + g].iter().fold(0f32, |m, v| m.max(v.abs()));
            for i in o..o + g {
                assert!((r[i] - x[i]).abs() <= max / 15.0 * 1.002, "q4 rounding error above max|x| / 15: {} -> {}", x[i], r[i]);
            }
        }
        return r;
    }
    for o in (0..x.len()).step_by(hd) {
        let max = x[o..o + hd].iter().fold(0f32, |m, v| m.max(v.abs()));
        let scale = max / 127.0;
        for i in o..o + hd {
            r[i] = match dtype {
                KvDtype::F32 => x[i],
                KvDtype::F16 => f16_to_f32(f32_to_f16(x[i])),
                KvDtype::Q8 => {
                    if scale == 0.0 {
                        0.0
                    } else {
                        (x[i] / scale).round_ties_even().clamp(-127.0, 127.0) * scale
                    }
                }
                KvDtype::Q4 => unreachable!(),
            };
            assert!((r[i] - x[i]).abs() <= max / 254.0 * 1.0001, "{dtype} rounding error above max|x| / 254");
        }
    }
    r
}

#[test]
fn attention_matches_decode_bit_for_bit_and_a_float64_reference() {
    for hidden in [128usize, 96, 256, 384, 80] {
        kv_attention(hidden);
    }
}

fn kv_attention(hidden: usize) {
    let (heads, kvh) = (4usize, 2usize);
    let hd = hidden / heads;
    let shape = HeadShape::new(heads, kvh, hd);
    let (kvd, qd) = (shape.kv_dim(), shape.q_dim());
    let (ctx, n) = (40usize, 23usize); // several tiles (at least two tasks per pool thread), plus remainders
    let mut rng = Rng(7 + hidden as u64);
    let k: Vec<f32> = (0..n * kvd).map(|_| rng.unit() * 2.0 - 1.0).collect();
    let v: Vec<f32> = (0..n * kvd).map(|_| rng.unit() * 2.0 - 1.0).collect();
    let q: Vec<f32> = (0..n * qd).map(|_| (rng.unit() * 2.0 - 1.0) * 3.0).collect();
    let q4ok = q4::supports(hd);
    // {type, recent window, rotated keys (q8 only: backend.kv-q8-rotate)}
    let cases = [(KvDtype::F32, 0, false), (KvDtype::F16, 0, false), (KvDtype::Q8, 0, false), (KvDtype::Q8, 0, true), (KvDtype::Q4, 0, false), (KvDtype::Q4, 5, false)];
    let pool = ThreadPool::new(3);
    for (dtype, recent, rot0) in cases {
        let rot = rot0 && q4ok; // q8 with rotated keys needs whole groups of 32 per head, as q4
        if (dtype == KvDtype::Q4 && !q4ok && recent > 0) || (rot0 && !q4ok) {
            continue;
        }
        let mut kv = KvCache::create_with(dtype, 1, shape, ctx, 64, recent, rot);
        let held = if dtype == KvDtype::Q4 && !q4ok { KvDtype::Q8 } else { dtype }; // q4 falls back to q8
        let want = format!("{held}{}{}", if rot { " rot" } else { "" }, if recent > 0 { format!(" recent={recent}") } else { String::new() });
        assert!(kv.format().starts_with(&format!("{want} ")), "kv format {} (wanted {want})", kv.format());
        kv.store(0, 0, &k, &v, n);
        for window in [0, 6] {
            for softcap in [0f32, 5.0] {
                for chunk in [0, 5] {
                    for sink_on in [false, true] {
                        if (chunk > 0 || sink_on) && softcap > 0.0 {
                            continue;
                        }
                        let sinks: Vec<f32> = (0..heads).map(|h| (h as f32 - 1.5) * 1.7).collect();
                        let scale = 0.2f32;
                        let opts = AttnOpts::new(window, scale, softcap).with_chunk(chunk).with_sinks(sink_on.then_some(&sinks[..]));
                        let mut prefill = vec![0f32; n * qd];
                        let mut decode = vec![0f32; n * qd];
                        kv.attention(&pool, 0, n, 0, &q, &mut prefill, &opts);
                        let mut one = vec![0f32; qd];
                        for t in 0..n {
                            kv.attention(&pool, 0, 1, t, &q[t * qd..(t + 1) * qd], &mut one, &opts);
                            decode[t * qd..(t + 1) * qd].copy_from_slice(&one);
                        }
                        // double-precision reference on the stored rows; q4 (and rotated q8): on the rotated K rows and
                        // queries, with the score scale divided by the block, exact (f16) rows for the keys a query reads
                        // from the recent window
                        let mut ks = stored(held, &k, hd);
                        let vs = stored(held, &v, hd);
                        let mut kx = ks.clone();
                        let mut vx = vs.clone();
                        let mut qs = q.clone();
                        let mut sc0 = scale as f64;
                        if held == KvDtype::Q4 || rot {
                            let mut kr = k.clone();
                            for o in (0..kr.len()).step_by(hd) {
                                q4::rotate(&mut kr, o, hd);
                            }
                            for o in (0..qs.len()).step_by(hd) {
                                q4::rotate(&mut qs, o, hd);
                            }
                            ks = stored(held, &kr, hd);
                            kx = stored(KvDtype::F16, &kr, hd);
                            vx = stored(KvDtype::F16, &v, hd);
                            sc0 = scale as f64 / q4::block(hd) as f64;
                        }
                        let group = heads / kvh;
                        let (mut max_ref, mut max_pd) = (0f64, 0f64);
                        for t in 0..n {
                            let len = t + 1;
                            let mut first = if window > 0 { len.saturating_sub(window as usize) } else { 0 };
                            if chunk > 0 {
                                first = first.max((len - 1) / chunk as usize * chunk as usize);
                            }
                            for h in 0..heads {
                                let ko = (h / group) * hd;
                                let mut sc = vec![0f64; len];
                                let mut max = if sink_on { sinks[h] as f64 } else { f64::NEG_INFINITY };
                                let ex_from = len.saturating_sub(recent);
                                for s in first..len {
                                    let kk = if s >= ex_from && recent > 0 { &kx } else { &ks };
                                    let mut d: f64 = (0..hd).map(|i| qs[t * qd + h * hd + i] as f64 * kk[s * kvd + ko + i] as f64).sum();
                                    d *= sc0;
                                    if softcap > 0.0 {
                                        d = (d / softcap as f64).tanh() * softcap as f64;
                                    }
                                    sc[s] = d;
                                    max = max.max(d);
                                }
                                let mut sum = if sink_on { (sinks[h] as f64 - max).exp() } else { 0.0 };
                                for s in first..len {
                                    sc[s] = (sc[s] - max).exp();
                                    sum += sc[s];
                                }
                                for i in 0..hd {
                                    let o: f64 = (first..len).map(|s| sc[s] / sum * (if s >= ex_from && recent > 0 { &vx } else { &vs })[s * kvd + ko + i] as f64).sum();
                                    let idx = t * qd + h * hd + i;
                                    max_ref = max_ref.max((o - prefill[idx] as f64).abs());
                                    max_pd = max_pd.max((prefill[idx] - decode[idx]).abs() as f64);
                                }
                            }
                        }
                        let what = format!("{} hd={hd} window={window} softcap={softcap} chunk={chunk} sinks={sink_on}", kv.format());
                        assert!(max_ref < 2e-6, "kv attention {what} vs double reference: max diff {max_ref}");
                        assert_eq!(bits(&prefill), bits(&decode), "kv attention {what}: tiled prefill vs decode differ (max {max_pd})");
                    }
                }
            }
        }
    }
}

/// The decode kernel (three parallel phases) and the tiled kernel, every pool size: the same bits.
#[test]
fn decode_and_tiled_kernels_agree_for_every_pool_size_and_layout() {
    let mut rng = Rng(11);
    for (dtype, recent) in [(KvDtype::F32, 0), (KvDtype::F16, 0), (KvDtype::Q8, 0), (KvDtype::Q4, 7)] {
        for (heads, kvh, hd) in [(16usize, 8usize, 64usize), (8, 8, 32), (6, 2, 128), (4, 1, 64)] {
            let shape = HeadShape::new(heads, kvh, hd);
            let (kvd, qd) = (shape.kv_dim(), shape.q_dim());
            let ctx = 700; // more than one KEY_BLOCK of 128 keys, a ragged last chunk
            let k = gauss_vec(&mut rng, ctx * kvd, 1.0);
            let v = gauss_vec(&mut rng, ctx * kvd, 1.0);
            let mut kv = KvCache::create_with(dtype, 1, shape, ctx, 64, recent, false);
            for p in (0..ctx).step_by(64) {
                let m = 64.min(ctx - p);
                kv.store(0, p, &k[p * kvd..(p + m) * kvd], &v[p * kvd..(p + m) * kvd], m);
            }
            let q = gauss_vec(&mut rng, 5 * qd, 2.0);
            let opts = AttnOpts::new(0, 0.1, 0.0);
            let mut reference = None;
            for threads in [1usize, 2, 5, 12] {
                let pool = ThreadPool::new(threads);
                let mut dec = vec![0f32; qd];
                kv.attention(&pool, 0, 1, 699, &q[..qd], &mut dec, &opts);
                let mut pre = vec![0f32; 5 * qd];
                kv.attention(&pool, 0, 5, 695, &q, &mut pre, &opts);
                // the last token of the chunk is the decode of position 699 only when the query is the same; use rows
                let mut last = vec![0f32; qd];
                kv.attention(&pool, 0, 1, 699, &q[4 * qd..], &mut last, &opts);
                assert_eq!(bits(&last), bits(&pre[4 * qd..]), "{dtype} {heads}/{kvh}x{hd} threads={threads}");
                let r = reference.get_or_insert_with(|| (dec.clone(), pre.clone()));
                assert_eq!(bits(&dec), bits(&r.0), "{dtype} {heads}/{kvh}x{hd} threads={threads}: decode");
                assert_eq!(bits(&pre), bits(&r.1), "{dtype} {heads}/{kvh}x{hd} threads={threads}: prefill");
            }
        }
    }
}

#[test]
fn attention_kernels_are_usable_through_the_rows_trait() {
    // the free functions take any KvRows: the paged cache (C5) calls them with its own gather
    let shape = HeadShape::new(4, 2, 64);
    let st = CpuKvStorage::new(KvDtype::F32, 1, shape, 16).unwrap();
    st.grow(4);
    let mut rng = Rng(5);
    let (k, v) = (gauss_vec(&mut rng, 64 * 128, 1.0), gauss_vec(&mut rng, 64 * 128, 1.0));
    let mut flat = KvCache::create(KvDtype::F32, 1, shape, 64);
    flat.store(0, 0, &k, &v, 64);
    for t in 0..64 {
        st.store_row(0, (t / 16) as u32, t % 16, &k, &v, t * 128);
    }
    let view = st.view(4).with_group(2);
    let q = gauss_vec(&mut rng, 3 * 256, 2.0);
    let opts = AttnOpts::new(0, 0.125, 0.0);
    let pool = ThreadPool::new(4);
    let (mut a, mut b, mut c) = (vec![0f32; 3 * 256], vec![0f32; 3 * 256], vec![0f32; 256]);
    flat.attention(&pool, 0, 3, 61, &q, &mut a, &opts);
    attention_tiled(&view, &pool, 0, 3, 61, &q, &mut b, &opts);
    assert_eq!(bits(&a), bits(&b), "the same kernels over slab memory");
    let mut ds = Vec::new();
    attention_decode(&view, &pool, &mut ds, 0, 63, &q[512..], &mut c, &opts);
    assert_eq!(bits(&c), bits(&b[512..]));
}

fn fill(kv: &mut KvCache, shape: HeadShape, n: usize, seed: u64) {
    let mut rng = Rng(seed);
    let kvd = shape.kv_dim();
    let layers = kv.geom().layers;
    for l in 0..layers {
        let k = gauss_vec(&mut rng, n * kvd, 1.0);
        let v = gauss_vec(&mut rng, n * kvd, 1.0);
        kv.store(l, 0, &k, &v, n);
    }
}

fn run_all(kv: &mut KvCache, pool: &ThreadPool, shape: HeadShape, pos: usize, q: &[f32]) -> Vec<f32> {
    let opts = AttnOpts::new(0, 0.2, 0.0);
    let layers = kv.geom().layers;
    let mut all = Vec::new();
    for l in 0..layers {
        let mut o = vec![0f32; shape.q_dim()];
        kv.attention(pool, l, 1, pos, q, &mut o, &opts);
        all.extend(o);
    }
    all
}

/// `KvStateTest.backendChecks` at the cache level: a state saved and loaded, or copied, continues with exactly the original
/// output; the first positions of a longer saved state (a stream, a seekable source) equal storing just those; a loaded
/// state saves to the same bytes.
#[test]
fn saved_copied_and_partially_loaded_caches_continue_exactly() {
    let shape = HeadShape::new(4, 2, 32);
    let pool = ThreadPool::new(3);
    let (n, part, ctx, layers) = (12usize, 7usize, 64usize, 2usize);
    let mut rng = Rng(21);
    let q = gauss_vec(&mut rng, shape.q_dim(), 2.0);
    for (dtype, recent, rot) in [(KvDtype::F32, 0, false), (KvDtype::F16, 0, false), (KvDtype::Q8, 0, false), (KvDtype::Q8, 0, true), (KvDtype::Q4, 0, false), (KvDtype::Q4, 5, false)] {
        let label = format!("{dtype} recent={recent} rot={rot}");
        let make = || KvCache::create_with(dtype, layers, shape, ctx, 16, recent, rot);
        let mut a = make();
        fill(&mut a, shape, n, 99);
        let mut bytes = Vec::new();
        a.write(n, &mut bytes).unwrap();
        let mut b = make();
        b.read(n, &mut &bytes[..]).unwrap();
        let mut c = make();
        c.copy_from(&a, n).unwrap();
        let want = run_all(&mut a, &pool, shape, n - 1, &q);
        assert_eq!(run_all(&mut b, &pool, shape, n - 1, &q), want, "{label}: saved + loaded continues exactly");
        assert_eq!(run_all(&mut c, &pool, shape, n - 1, &q), want, "{label}: copied continues exactly");
        let mut again = Vec::new();
        b.write(n, &mut again).unwrap();
        assert_eq!(again, bytes, "{label}: a loaded state saves to the same bytes");

        // the first `part` of the `n` saved positions: from a stream (skipped by reading) and from a file (seek)
        let mut e = make();
        // what prefilling just those positions gives: the same rows, stored again
        for l in 0..layers {
            let mut rng = Rng(99);
            let kvd = shape.kv_dim();
            let mut k = Vec::new();
            let mut v = Vec::new();
            for ll in 0..=l {
                k = gauss_vec(&mut rng, n * kvd, 1.0);
                v = gauss_vec(&mut rng, n * kvd, 1.0);
                let _ = ll;
            }
            e.store(l, 0, &k[..part * kvd], &v[..part * kvd], part);
        }
        let mut d = make();
        d.read_prefix(part, n, &mut &bytes[..]).unwrap();
        let (mut sd, mut sb, mut se) = (Vec::new(), Vec::new(), Vec::new());
        d.write(part, &mut sd).unwrap();
        b.write(part, &mut sb).unwrap();
        e.write(part, &mut se).unwrap();
        assert_eq!(sd, sb, "{label}: a partial load holds the first rows bit for bit");
        if recent == 0 {
            assert_eq!(sd, se, "{label}: the first {part} of {n} saved positions equal storing just those");
        }
        assert_eq!(run_all(&mut d, &pool, shape, part - 1, &q), run_all(&mut b, &pool, shape, part - 1, &q), "{label}: partial load (stream)");
        let mut f = make();
        let mut cur = Cursor::new(bytes.clone());
        f.read_prefix_seekable(part, n, &mut cur).unwrap();
        assert_eq!(cur.position() as usize, bytes.len(), "{label}: a partial load consumes the whole state");
        let mut sf = Vec::new();
        f.write(part, &mut sf).unwrap();
        assert_eq!(sf, sd, "{label}: partial load (seek)");
    }
}

#[test]
fn copy_and_read_refuse_what_does_not_fit() {
    let shape = HeadShape::new(4, 2, 32);
    let mut a = KvCache::create_with(KvDtype::F16, 1, shape, 16, 16, 0, false);
    let b = KvCache::create_with(KvDtype::F32, 1, shape, 16, 16, 0, false);
    let e = a.copy_from(&b, 4).unwrap_err().to_string();
    assert_eq!(e, "cannot copy a f32 layers=1 kvDim=64 headDim=32 cache into a f16 layers=1 kvDim=64 headDim=32 one");
    let big = KvCache::create_with(KvDtype::F16, 1, shape, 32, 16, 0, false);
    assert!(a.copy_from(&big, 20).is_err(), "n beyond the context");
    assert!(a.read(17, &mut &[0u8; 0][..]).unwrap_err().to_string().contains("the saved cache holds 17 positions, the context is 16"));
    assert!(a.read_prefix(5, 4, &mut &[0u8; 0][..]).unwrap_err().to_string().contains("5 positions requested, 4 saved"));
    let mut full = Vec::new();
    big.write(4, &mut full).unwrap();
    let e = a.read(4, &mut &full[..full.len() - 1]).unwrap_err().to_string();
    assert!(e.contains("truncated"), "{e}");
    // a q4 request for a head size that is not whole groups is a q8 cache
    let odd = KvCache::create_with(KvDtype::Q4, 1, HeadShape::new(2, 2, 24), 16, 16, 5, false);
    assert_eq!(odd.stored_type(), KvDtype::Q8);
}

/// q4's recent window after a copy: the ring of the copy keeps only the rows whose slot still holds them, the rest is read
/// from the q4 rows (as after a rollback); rows stored afterwards fill the ring again.
#[test]
fn q4_window_forgets_rows_a_rollback_overwrote() {
    let shape = HeadShape::new(2, 2, 32);
    let kvd = shape.kv_dim();
    let mut rng = Rng(3);
    let pool = ThreadPool::new(2);
    let (k, v) = (gauss_vec(&mut rng, 40 * kvd, 1.0), gauss_vec(&mut rng, 40 * kvd, 1.0));
    let store = |kv: &mut KvCache, from: usize, to: usize| {
        let mut p = from;
        while p < to {
            let m = 4.min(to - p); // the backend's batch: the ring keeps 6 + 4 rows
            kv.store(0, p, &k[p * kvd..(p + m) * kvd], &v[p * kvd..(p + m) * kvd], m);
            p += m;
        }
    };
    let mut a = KvCache::create_with(KvDtype::Q4, 1, shape, 40, 4, 6, false);
    store(&mut a, 0, 30);
    // 20 positions copied: the ring of the source holds [20, 30), so none of [14, 20) is exact in the copy
    let mut b = KvCache::create_with(KvDtype::Q4, 1, shape, 40, 4, 6, false);
    b.copy_from(&a, 20).unwrap();
    let mut plain = KvCache::create_with(KvDtype::Q4, 1, shape, 40, 4, 0, false);
    store(&mut plain, 0, 20);
    let q = gauss_vec(&mut rng, shape.q_dim(), 2.0);
    let opts = AttnOpts::new(0, 0.2, 0.0);
    let (mut x, mut y) = (vec![0f32; shape.q_dim()], vec![0f32; shape.q_dim()]);
    b.attention(&pool, 0, 1, 19, &q, &mut x, &opts);
    plain.attention(&pool, 0, 1, 19, &q, &mut y, &opts);
    assert_eq!(bits(&x), bits(&y), "a copy that lost its ring reads the q4 rows");
    // and a source whose ring still holds them keeps them exact
    let mut fresh = KvCache::create_with(KvDtype::Q4, 1, shape, 40, 4, 6, false);
    store(&mut fresh, 0, 20);
    let mut c = KvCache::create_with(KvDtype::Q4, 1, shape, 40, 4, 6, false);
    c.copy_from(&fresh, 20).unwrap();
    let (mut u, mut w) = (vec![0f32; shape.q_dim()], vec![0f32; shape.q_dim()]);
    fresh.attention(&pool, 0, 1, 19, &q, &mut u, &opts);
    c.attention(&pool, 0, 1, 19, &q, &mut w, &opts);
    assert_eq!(bits(&u), bits(&w), "a copy keeps the exact rows the ring still holds");
    assert_ne!(bits(&u), bits(&y), "the window changes the output");
    // rows stored after the copy fill the ring: the copy continues like the original
    store(&mut b, 20, 30);
    let (mut p, mut r) = (vec![0f32; shape.q_dim()], vec![0f32; shape.q_dim()]);
    a.attention(&pool, 0, 1, 29, &q, &mut p, &opts);
    b.attention(&pool, 0, 1, 29, &q, &mut r, &opts);
    assert_eq!(bits(&p), bits(&r));
}

/// The simulation of the shipped q4 (rotated K, group 32, no window, symmetric) equals the f32 cache of the dequantized rows
/// up to the rounding of the shipped half scales and levels; a window keeps the recent rows exact.
#[test]
fn q4_simulation_tracks_the_f32_cache() {
    use jllm_cpu::kv::q4sim::Q4SimConfig;
    let shape = HeadShape::new(4, 2, 64);
    let (kvd, qd) = (shape.kv_dim(), shape.q_dim());
    let mut rng = Rng(8);
    let pool = ThreadPool::new(2);
    let n = 48;
    let (k, v) = (gauss_vec(&mut rng, n * kvd, 1.0), gauss_vec(&mut rng, n * kvd, 1.0));
    let q = gauss_vec(&mut rng, 4 * qd, 2.0);
    let opts = AttnOpts::new(0, 0.125, 0.0);
    let mut exact = KvCache::create(KvDtype::F32, 1, shape, 64);
    exact.store(0, 0, &k, &v, n);
    let mut want = vec![0f32; 4 * qd];
    exact.attention(&pool, 0, 4, 44, &q, &mut want, &opts);
    let mut sim = KvCache::q4_sim(1, shape, 64, Q4SimConfig { symh: true, ..Q4SimConfig::default() });
    sim.store(0, 0, &k, &v, n);
    let mut got = vec![0f32; 4 * qd];
    sim.attention(&pool, 0, 4, 44, &q, &mut got, &opts);
    let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(err < 0.6, "q4 simulation error against f32: {err}");
    // the normalized rotation of the simulation is the shipped one divided by a power of two, so it quantizes the same way:
    // the shipped q4 cache and the simulation agree up to float rounding
    let mut real = KvCache::create_with(KvDtype::Q4, 1, shape, 64, 64, 0, false);
    real.store(0, 0, &k, &v, n);
    let mut rg = vec![0f32; 4 * qd];
    real.attention(&pool, 0, 4, 44, &q, &mut rg, &opts);
    let errr = got.iter().zip(&rg).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(errr < 1e-4, "q4 simulation vs the shipped q4 cache: {errr}");
    // with a window of every position the simulation reads exact (f16) rows: close to f32 to half precision
    let mut win = KvCache::q4_sim(1, shape, 64, Q4SimConfig { recent: 64, rot_k: false, ..Q4SimConfig::default() });
    win.store(0, 0, &k, &v, n);
    let mut gw = vec![0f32; 4 * qd];
    win.attention(&pool, 0, 4, 44, &q, &mut gw, &opts);
    let errw = gw.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(errw < 2e-3, "exact window error {errw}");
    assert!(jllm_cpu::kv::q4sim::stats().contains("rel rms err"));
    // the simulation saves its (dequantized) f32 rows and refuses a copy
    let mut bytes = Vec::new();
    sim.write(n, &mut bytes).unwrap();
    assert_eq!(bytes.len(), n * 2 * kvd * 4);
    assert!(sim.copy_from(&exact, 4).is_err());
}

// ------------------------------------------------------------------------------------------------ LongContextTest

fn key(pos: usize, layer: usize, e: usize) -> f32 {
    (((pos as u64 * 31 + e as u64 * 17 + layer as u64 * 7) % 257) as f32) / 128.0 - 1.0
}

fn val(pos: usize, layer: usize, e: usize) -> f32 {
    (((pos as u64 * 13 + e as u64 * 29 + layer as u64 * 3) % 251) as f32) / 125.0 - 1.0
}

/// Max abs difference between `out` and the float64 attention of query `q` over keys `[0, len)` of kv head `kvh`.
fn reference(q: &[f32], len: usize, kvh: usize, layer: usize, hd: usize, scale: f32, out: &[f32]) -> f64 {
    let mut s = vec![0f64; len];
    let mut max = f64::NEG_INFINITY;
    for (p, sp) in s.iter_mut().enumerate() {
        let d: f64 = (0..hd).map(|i| q[i] as f64 * key(p, layer, kvh * hd + i) as f64).sum();
        *sp = d * scale as f64;
        max = max.max(*sp);
    }
    let mut sum = 0f64;
    for x in s.iter_mut() {
        *x = (*x - max).exp();
        sum += *x;
    }
    (0..hd)
        .map(|i| {
            let acc: f64 = (0..len).map(|p| s[p] * val(p, layer, kvh * hd + i) as f64).sum();
            (acc / sum - out[i] as f64).abs()
        })
        .fold(0.0, f64::max)
}

fn long_context(n: usize) {
    let (layers, kv_heads, group, hd) = (4usize, 4usize, 2usize, 32usize);
    let shape = HeadShape::new(kv_heads * group, kv_heads, hd);
    let (kvd, qd) = (shape.kv_dim(), shape.q_dim());
    let st = CpuKvStorage::new(KvDtype::F32, layers, shape, 16).unwrap();
    let blocks = n.div_ceil(16);
    st.grow(blocks);
    let bytes = blocks as u64 * st.block_bytes as u64;
    println!("{n} positions, {blocks} blocks of 16, {:.2} GB; position x kvDim x layers = {} (2^31 = {})", bytes as f64 / 1e9, n * kvd * layers, 1u64 << 31);
    if n >= 1 << 20 {
        assert!(bytes >= 1 << 32, "the test should reach 2^32 bytes");
    }
    // row p: k[i] and v[i] are fixed functions of (position, layer, element), so the reference needs no copy
    let mut k = vec![0f32; kvd];
    let mut v = vec![0f32; kvd];
    for pos in 0..n {
        for l in 0..layers {
            for e in 0..kvd {
                k[e] = key(pos, l, e);
                v[e] = val(pos, l, e);
            }
            st.store_row(l, (pos / 16) as u32, pos % 16, &k, &v, 0);
        }
    }
    let view = st.view(blocks).with_group(group);
    let pool = ThreadPool::new(4);
    let scale = (1.0 / (hd as f64).sqrt()) as f32;
    let opts = AttnOpts::new(0, scale, 0.0);
    for layer in [0, layers - 1] {
        // the last token (decode), and a 64-token chunk at the end (prefill tiles)
        for n1 in [1usize, 64] {
            let pos = n - n1;
            let q: Vec<f32> = (0..n1 * qd).map(|i| (i as f64 * 0.37 + layer as f64).sin() as f32).collect();
            let mut out = vec![0f32; n1 * qd];
            let t = std::time::Instant::now();
            if n1 == 1 {
                let mut ds = Vec::new();
                attention_decode(&view, &pool, &mut ds, layer, pos, &q, &mut out, &opts);
            } else {
                attention_tiled(&view, &pool, layer, n1, pos, &q, &mut out, &opts);
            }
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let rows: &[usize] = if n1 == 1 { &[0] } else { &[0, 31, 63] };
            let mut worst = 0f64;
            for &r in rows {
                for h in (0..shape.heads).step_by(3) {
                    let o = r * qd + h * hd;
                    worst = worst.max(reference(&q[o..o + hd], pos + r + 1, h / group, layer, hd, scale, &out[o..o + hd]));
                }
            }
            println!("layer {layer}, {n1} token(s) at {pos}: {ms:.0} ms, max error against float64 {worst:.2e}");
            assert!(worst < 2e-5, "layer {layer}, {n1} token(s) at {pos}: error {worst:e}");
        }
    }
}

#[test]
fn long_context_through_the_slabs_small() {
    long_context(1 << 14);
}

/// A million positions: the byte offsets of the blocks pass 2^32 (4.3 GB of f32 keys and values over four layers of a small
/// model). Needs about 5 GB of memory: `cargo test -p jllm-cpu --release --test kv_cache -- --ignored long_context`.
#[test]
#[ignore = "needs ~5 GB of memory and a minute"]
fn long_context_a_million_positions() {
    long_context(1 << 20);
}
