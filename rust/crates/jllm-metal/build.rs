//! Compiles the Objective-C shim `src/main/native/jllm_metal.m` into the crate on macOS (UNVERIFIED: this machine is
//! Linux, so the macOS branch has never run; it mirrors `scripts/build-native.sh`: `clang -O2 -fobjc-arc ... -framework
//! Metal -framework Foundation`). On every other target it does nothing: the emulator (`EmuDevice`) is loaded at run
//! time with `libloading` and needs no build step here (see `scripts/build-metal-emu.sh`).

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if os != "macos" {
        return;
    }
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    // the shim is the Java project's own file: it is compiled from there, never copied
    let shim = manifest.join("../../../src/main/native/jllm_metal.m");
    println!("cargo:rerun-if-changed={}", shim.display());
    cc::Build::new()
        .file(&shim)
        .flag("-fobjc-arc")
        .flag("-O2")
        .flag("-Wno-deprecated-declarations")
        .compile("jllm_metal_shim");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
}
