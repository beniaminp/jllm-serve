//! The kernels against the Java engine's outputs (fixtures/cpu, made by xtask/scripts/gen-cpu-fixtures.sh from the Java
//! classes compiled on Java 21): the activation quantizer bit for bit, the int8 and float row dots of every block type
//! within float summation order, and the fast-math / float kernels of `VectorKernels`.
//!
//! The Java machine that made the fixtures has 16 float lanes (AVX-512); the Rust float kernels fix 8, so sums that add many
//! products agree within about 1e-6 of the sum of the absolute products, and everything elementwise (exp, tanh, rope,
//! combine, softcap) agrees bit for bit.

mod common;
use common::*;
use jllm_cpu::vector;
use jllm_cpu::{Activation, Level, gguf_float, int8};
use jllm_formats::{Bytes, QTensor, QType, qtensor};

#[test]
fn activation_quantizer_matches_java_bit_for_bit() {
    let c = read_container("quantize.bin");
    let x = f32s(&c["x"]);
    let (q, d, s) = (&c["q"], f32s(&c["d"]), i32s(&c["s"]));
    for l in Level::all_supported() {
        let mut a = Activation::new();
        a.quantize_at(l, &x);
        assert_eq!(a.q().iter().map(|&v| v as u8).collect::<Vec<_>>(), *q, "{l} q");
        assert_eq!(bits(a.d()), bits(&d), "{l} d");
        assert_eq!(a.s(), &s[..], "{l} s");
    }
}

fn load(name: &str) -> (QTensor, QType) {
    let (t, file) = match name {
        "Q4_0" | "Q8_0" => (if name == "Q4_0" { QType::Q4_0 } else { QType::Q8_0 }, format!("engine-{name}.blocks")),
        "Q4_0G" => (QType::Q4_0G, "gguf-Q4_0.blocks".into()),
        "Q8_0G" => (QType::Q8_0G, "gguf-Q8_0.blocks".into()),
        n => (QType::parse_ggml(n), format!("gguf-{n}.blocks")),
    };
    let mut b = std::fs::read(fixture_dir().join(file)).unwrap();
    if t.scale_bytes() > 0 {
        b.resize(qtensor::byte_size(t, 4, 512), 0);
        (QTensor::view(t, 4, 512, Bytes::from_vec(b)).unwrap(), t)
    } else {
        (QTensor::mapped(t, 4, 512, Bytes::from_vec(b)).unwrap(), t)
    }
}

trait ParseGgml {
    fn parse_ggml(n: &str) -> QType;
}
impl ParseGgml for QType {
    fn parse_ggml(n: &str) -> QType {
        *QType::ALL.iter().find(|t| t.name() == n).unwrap_or_else(|| panic!("{n}"))
    }
}

#[test]
fn row_dots_match_the_java_kernels_for_every_type() {
    let k = read_container("kernels.bin");
    let xv = f32s(&k["xv"]);
    let vq = &k["vq_nat"];
    let mut a = Activation::new();
    a.quantize(&xv);
    assert_eq!(a.q().iter().map(|&v| v as u8).collect::<Vec<_>>(), *vq, "the activation of the row-dot fixtures");
    let names = [
        "Q4_0", "Q8_0", "Q4_0G", "Q8_0G", "Q4_K", "Q5_K", "Q2_K", "Q6_K", "Q4_1", "Q5_0", "Q5_1", "Q3_K", "IQ4_NL", "IQ4_XS", "MXFP4",
    ];
    let mut checked = 0;
    for name in names {
        let (w, t) = load(name);
        let jf = f32s(&k[&format!("{name}.float")]);
        let ji = f32s(&k[&format!("{name}.int8")]);
        let mut scratch = vec![];
        for r in 0..4 {
            let mut row = vec![0f32; 512];
            w.dequantize_row(r, &mut row);
            let abs_f: f64 = row.iter().zip(&xv).map(|(a, b)| (*a as f64 * *b as f64).abs()).sum();
            let got = gguf_float::dot_row(&w, r, &xv, &mut scratch);
            assert!(((got - jf[r]) as f64).abs() <= 2e-5 * abs_f, "{name} float row {r}: {got} vs Java {}", jf[r]);
            if ji[r].is_nan() {
                continue; // Java has no int8 kernel for Q2_K
            }
            let abs_i: f64 = row.iter().enumerate().map(|(i, w)| (*w as f64 * a.q()[i] as f64 * a.d()[i / 32] as f64).abs()).sum();
            for l in Level::all_supported() {
                let got = int8::dot_row(l, &w, r, &a, 0);
                assert!(((got - ji[r]) as f64).abs() <= 3e-5 * abs_i, "{name} {t} {l} int8 row {r}: {got} vs Java {}", ji[r]);
                checked += 1;
            }
        }
    }
    println!("{checked} int8 row dots compared with Java");
}

fn close(got: &[f32], want: &[f32], rel: f32, what: &str) {
    assert_eq!(got.len(), want.len());
    for i in 0..got.len() {
        assert!((got[i] - want[i]).abs() <= rel * (1.0 + want[i].abs()), "{what}[{i}]: {} vs Java {}", got[i], want[i]);
    }
}

#[test]
fn fast_math_is_java_bit_for_bit() {
    let v = read_container("vector.bin");
    let ex = f32s(&v["ex"]);
    let exp: Vec<f32> = ex.iter().map(|&x| vector::exp_fast(x)).collect();
    let tanh: Vec<f32> = ex.iter().map(|&x| vector::tanh_fast(x)).collect();
    assert_eq!(bits(&exp), bits(&f32s(&v["exp"])), "expFast");
    assert_eq!(bits(&tanh), bits(&f32s(&v["tanh"])), "tanhFast");
    let more = f32s(&v["more"]);
    let me: Vec<f32> = more.iter().map(|&x| vector::exp_fast(x)).collect();
    let mt: Vec<f32> = more.iter().map(|&x| vector::tanh_fast(x)).collect();
    assert_eq!(bits(&me), bits(&f32s(&v["more_exp"])), "expFast edge cases");
    assert_eq!(bits(&mt), bits(&f32s(&v["more_tanh"])), "tanhFast edge cases");
}

#[test]
fn float_kernels_match_java() {
    let v = read_container("vector.bin");
    // softmaxExp: elementwise exact, the sum within lane-order rounding
    let mut sm = f32s(&v["sm_in"]);
    let ss = f32s(&v["sm_sum"]);
    let sum = vector::softmax_exp_with(&mut sm, ss[1], true);
    assert_eq!(bits(&sm), bits(&f32s(&v["sm_out"])), "softmax numerators");
    assert!((sum - ss[0]).abs() <= 1e-5 * ss[0], "softmax sum {sum} vs {}", ss[0]);
    // siluMul: the lanes of Java's 16-wide loop (first 192) are exact; the tail differs only by exp_fast vs libm exp
    let (g, u) = (f32s(&v["g"]), f32s(&v["u"]));
    let mut o = vec![0f32; 203];
    vector::silu_mul_with(&g, &u, &mut o, true);
    let want = f32s(&v["silu_out"]);
    assert_eq!(bits(&o[..192]), bits(&want[..192]));
    close(&o, &want, 1e-6, "siluMul");
    // softcap exact
    let mut cap = f32s(&v["cap_in"]);
    vector::softcap_fast(&mut cap, 30.0);
    assert_eq!(bits(&cap), bits(&f32s(&v["cap_out"])));
    // rmsnorm: sum of squares in another lane order
    let (rin, rw) = (f32s(&v["rms_in"]), f32s(&v["rms_w"]));
    let mut ro = vec![0f32; 256];
    vector::rmsnorm_row(&rin, &mut ro, &rw, 1e-6);
    close(&ro, &f32s(&v["rms_out"]), 2e-6, "rmsnorm");
    // rope, combine exact
    let mut rv = f32s(&v["rope_in"]);
    vector::rope(&mut rv, 64, &f32s(&v["cos"]), &f32s(&v["sin"]));
    assert_eq!(bits(&rv), bits(&f32s(&v["rope_out"])));
    let mut cx = f32s(&v["cx"]);
    vector::combine(&f32s(&v["cw"]), &f32s(&v["cd"]), 50, &mut cx);
    assert_eq!(bits(&cx), bits(&f32s(&v["cx_out"])));
    // dots
    let (da, db) = (f32s(&v["da"]), f32s(&v["db"]));
    let dots = f32s(&v["dots"]);
    let abs = |n: usize| da[..n].iter().zip(&db).map(|(a, b)| (a * b).abs()).sum::<f32>();
    for (got, want, n) in [
        (vector::dot(&da, &db), dots[0], 1000),
        (vector::dot(&da[..61], &db[..61]), dots[1], 61),
        (vector::dot(&da[..16], &db[..16]), dots[2], 16),
        (vector::sum_squares(&da), dots[3], 1000),
    ] {
        let tol = 1e-5 * if n == 1000 && dots[3] == want { da.iter().map(|a| a * a).sum::<f32>() } else { abs(n) };
        assert!((got - want).abs() <= tol, "dot of {n}: {got} vs {want}");
    }
    let (w4, x4) = (f32s(&v["w4"]), f32s(&v["x4"]));
    let mut o4 = [0f32; 4];
    vector::dot4(&w4, 64, &x4[..64], &mut o4, false);
    close(&o4, &f32s(&v["dot4"]), 1e-5, "dot4");
    let mut tile = [[0f32; 4]; 4];
    let xs = [0, 1, 2, 3].map(|i| &x4[i * 64..(i + 1) * 64]);
    vector::dot4x4(&w4, 64, xs, &mut tile, false);
    let flat: Vec<f32> = tile.iter().flatten().copied().collect();
    close(&flat, &f32s(&v["dot4x4"]), 1e-5, "dot4x4");
    // the tile is bit-identical to the untiled kernels (every accumulator follows dot4's order)
    for (i, t) in tile.iter().enumerate() {
        let mut one = [0f32; 4];
        vector::dot4(&w4, 64, xs[i], &mut one, false);
        assert_eq!(bits(t), bits(&one));
    }
}
