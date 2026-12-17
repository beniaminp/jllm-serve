//! `MetalTuner` on the CPU emulator (`EmuDevice`): the self-check of the newer kernels against the established ones,
//! its decisions and the cache file. Skipped with a message when the emulator library is absent (see
//! `emu_kernels.rs`).

use jllm_formats::{QTensor, QType};
use jllm_metal::kernels::KvDtype;
use jllm_metal::tuner::{Force, FlashForm, GqaDims, Tuner, TunerConfig};
use jllm_metal::{KernelConfig, Metal, MetalKernels, OpenOptions, emu_lock, find_emulator_library};
use std::collections::BTreeMap;
use std::path::PathBuf;

const KERNELS: &str = include_str!("../../../../src/main/resources/org/robomiri/jllm/metal/kernels.metal");

fn setup() -> Option<(std::sync::MutexGuard<'static, ()>, MetalKernels)> {
    if find_emulator_library().is_none() {
        eprintln!("SKIP: libjllm_metal_emu not found (run scripts/build-metal-emu.sh, copy it to rust/fixtures/cache/metal-emu/)");
        return None;
    }
    let g = emu_lock();
    let m = Metal::create_kernels(&OpenOptions::emulator()).expect("emulator context");
    Some((g, MetalKernels::new(m, 1e-6, KernelConfig::default()).expect("kernels")))
}

/// A cache file in a fresh temporary directory; keep the guard alive for the test (the directory goes with it).
fn cache_file(tag: &str) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::Builder::new().prefix(&format!("jllm-tuner-{tag}-")).tempdir().unwrap();
    let path = dir.path().join("metal-tuning.properties");
    (dir, path)
}

/// `Metal.sourceHash` on the emulator: Java's hashCode of the kernel source in hex, plus `-emu`.
fn source_hash() -> String {
    format!("{:x}-emu", jllm_metal::java::java_string_hash(KERNELS) as u32)
}

/// The device name as the cache key spells it (`MetalTuner` replaces spaces, `=` and `:`).
fn device(k: &MetalKernels) -> String {
    k.metal.device_name().replace([' ', '=', ':'], "_")
}

const G: GqaDims = GqaDims { heads: 4, kv_heads: 2, head_dim: 64 };

#[test]
fn source_hash_is_java_hash_of_kernels_metal() {
    let Some((_g, k)) = setup() else { return };
    assert_eq!(k.metal.source_hash, source_hash());
}

#[test]
fn decode_attention_is_chosen_on_agreement_and_cached_as_java_does() {
    let Some((_g, mut k)) = setup() else { return };
    let (_dir, path) = cache_file("dec");
    let tuner = Tuner::new(&path, TunerConfig::default());
    let use_it = tuner.decode_attention(&mut k, G, KvDtype::F32, "attention_g2_d64", 2).unwrap();
    assert!(use_it, "attention_dec agrees with attention_t on the emulator, so it is chosen (no timing there)");
    let cache = tuner.load_cache();
    let key = format!("{}|{}|decattn|hd64|4x2|F32|c32", device(&k), source_hash());
    assert_eq!(cache.get(&key).map(String::as_str), Some("1"), "cache file {:?} holds {:?}", path, cache);
    // a new process (a new tuner) reads the answer from the file instead of running the check again: plant the other
    // answer and check it is returned
    let mut planted = cache.clone();
    planted.insert(key.clone(), "0".into());
    tuner.store_cache(&planted);
    let fresh = Tuner::new(&path, TunerConfig::default());
    assert!(!fresh.decode_attention(&mut k, G, KvDtype::F32, "attention_g2_d64", 2).unwrap(), "the cached answer is used");
}

#[test]
fn one_answer_per_process_for_decode_attention() {
    let Some((_g, mut k)) = setup() else { return };
    let (_dir, path) = cache_file("memo");
    let tuner = Tuner::new(&path, TunerConfig::default());
    let first = tuner.decode_attention(&mut k, G, KvDtype::F16, "attention_g2_d64", 2).unwrap();
    // the file is changed under the tuner's feet; this process keeps its first answer (Java: DEC_DECISIONS)
    let mut changed = tuner.load_cache();
    for v in changed.values_mut() {
        *v = if first { "0".into() } else { "1".into() };
    }
    tuner.store_cache(&changed);
    assert_eq!(tuner.decode_attention(&mut k, G, KvDtype::F16, "attention_g2_d64", 2).unwrap(), first);
}

#[test]
fn forced_choices_skip_the_check() {
    let Some((_g, mut k)) = setup() else { return };
    let (_dir, path) = cache_file("forced");
    let off = Tuner::new(&path, TunerConfig { decode_attention: Force::Off, ..TunerConfig::default() });
    assert!(!off.decode_attention(&mut k, G, KvDtype::F32, "attention_g2_d64", 2).unwrap());
    assert!(!path.exists(), "a forced choice writes no cache");
    let on = Tuner::new(&path, TunerConfig { decode_attention: Force::On, ..TunerConfig::default() });
    assert!(on.decode_attention(&mut k, G, KvDtype::F32, "attention_g2_d64", 2).unwrap());
    // -Djllm.metal.flashDecode=true turns the decode-attention choice off (the user asked for the other split kernel)
    let flash = Tuner::new(&path, TunerConfig { flash_decode: Force::On, ..TunerConfig::default() });
    assert!(!flash.decode_attention(&mut k, G, KvDtype::F32, "attention_g2_d64", 2).unwrap());
}

#[test]
fn flash_decide_checks_both_prefill_forms_and_flash_decoding() {
    let Some((_g, mut k)) = setup() else { return };
    let (_dir, path) = cache_file("flash");
    let tuner = Tuner::new(&path, TunerConfig::default());
    let d = tuner.decide(&mut k, G, KvDtype::F32, "attention_g2_d64", 2, 0).unwrap();
    eprintln!("flash decide (F32): {d:?}, kernel {}", k.flash_prefill_kernel);
    assert!(d.flash_prefill, "a flash prefill form agrees with attention_t on the emulator: {}", d.note);
    assert!(d.flash_decode, "flash decoding agrees with attention_t on the emulator: {}", d.note);
    let cache = tuner.load_cache();
    let key = format!("{}|{}|hd64|g2|F32", device(&k), source_hash());
    let v = cache.get(&key).expect("cached under the Java key");
    assert!(v.starts_with("flashPrefill=1,flashDecode=1,fb="), "{v}");
    // the form on emulator: attention_fb when it agrees (the newer kernel is the one exercised)
    assert_eq!(k.flash_prefill_kernel, if v.ends_with("fb=1") { "attention_fb" } else { "attention_fa" });
}

#[test]
fn q4_cache_keys_carry_the_recent_window() {
    let Some((_g, mut k)) = setup() else { return };
    let (_dir, path) = cache_file("q4");
    let tuner = Tuner::new(&path, TunerConfig::default());
    // a q4 cache takes the q4 attention kernel of its shape (the Java caller picks it, as the F32 name is not a q4 kernel)
    let d = tuner.decide(&mut k, G, KvDtype::Q4, "attention_g1_d64_q4", 1, 64).unwrap();
    eprintln!("flash decide (Q4, recent 64): {d:?}");
    assert!(d.flash_decode, "{}", d.note);
    let cache = tuner.load_cache();
    assert!(cache.contains_key(&format!("{}|{}|hd64|g2|Q4r64", device(&k), source_hash())), "{:?}", cache.keys().collect::<Vec<_>>());
}

#[test]
fn forced_flash_modes_follow_the_properties() {
    let Some((_g, mut k)) = setup() else { return };
    let (_dir, path) = cache_file("flash-forced");
    let cfg = TunerConfig { flash_prefill: Force::Off, flash_decode: Force::On, flash_form: FlashForm::Fb, ..TunerConfig::default() };
    let tuner = Tuner::new(&path, cfg);
    let d = tuner.decide(&mut k, G, KvDtype::F32, "attention_g2_d64", 2, 0).unwrap();
    assert_eq!(d, jllm_metal::tuner::Decision { flash_prefill: false, flash_decode: true, note: "forced".into() });
    assert_eq!(k.flash_prefill_kernel, "attention_fb");
    assert!(!path.exists(), "forced choices write no cache");
}

#[test]
fn decode_threads_on_the_emulator_is_the_default_unless_forced() {
    let Some((_g, mut k)) = setup() else { return };
    let (_dir, path) = cache_file("threads");
    let t = QTensor::quantize(QType::Q8_0, 8, 64, &|r, out| {
        for (i, v) in out.iter_mut().enumerate() {
            *v = ((r * 64 + i) as f32 * 0.37).sin();
        }
    })
    .unwrap();
    let buf = k.wrap(t.data()).unwrap();
    let tuner = Tuner::new(&path, TunerConfig::default());
    assert_eq!(tuner.decode_threads(&mut k, &t, &buf).unwrap(), jllm_metal::constants::MM_THREADS);
    assert!(!path.exists(), "the emulator keeps the default and writes no cache");
    let forced = Tuner::new(&path, TunerConfig { decode_threads: Some(64), ..TunerConfig::default() });
    assert_eq!(forced.decode_threads(&mut k, &t, &buf).unwrap(), 64);
}

/// The cache file is `java.util.Properties` text: the Rust writer's output must parse back to the same map, and a file
/// written by Java (`rust/fixtures/metal/java_tuning.properties`, from `Properties.store`) must load here.
#[test]
fn cache_file_round_trips_and_reads_java_files() {
    let (_dir, path) = cache_file("props");
    let tuner = Tuner::new(&path, TunerConfig::default());
    let mut m = BTreeMap::new();
    m.insert("emulator|abc-emu|decattn|hd64|4x2|F32|c32".to_string(), "1".to_string());
    m.insert("Apple_M4|1f|mvQ8_0|128x64".to_string(), "128".to_string());
    tuner.store_cache(&m);
    assert_eq!(tuner.load_cache(), m);
    let java = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/metal/java_tuning.properties")).unwrap();
    // the same three entries as Java's Properties.store wrote them: the body lines agree byte for byte (Java writes its
    // hash-table order and the date line, which are not compared)
    let same: BTreeMap<String, String> = jllm_base::properties::parse(&java).unwrap();
    tuner.store_cache(&same);
    let rust_body = |text: &str| {
        let mut v: Vec<String> = text.lines().filter(|l| !l.starts_with('#')).map(str::to_string).collect();
        v.sort();
        v
    };
    let written = std::fs::read_to_string(&path).unwrap();
    let mut want = rust_body(&java);
    want.sort();
    assert_eq!(rust_body(&written), want, "Rust's store writes Java's body lines");
    let parsed = jllm_base::properties::parse(&java).unwrap();
    assert_eq!(parsed.get("Metal_emulator_(CPU,_1022_kernels)|1f108815-emu|decattn|hd64|4x2|F32|c32").map(String::as_str), Some("1"));
    assert_eq!(parsed.get("Metal_emulator_(CPU,_1022_kernels)|1f108815-emu|hd64|g2|F32").map(String::as_str), Some("flashPrefill=1,flashDecode=1,fb=1"));
}
