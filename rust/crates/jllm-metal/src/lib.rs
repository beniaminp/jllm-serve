//! Metal device (shim or emulator), kernels and the Metal backends.
//!
//! Work packages X1 (device seam, params, constants), X2 (`MetalKernels`, `DecodeProgram`) and X7 (emulator tests) of
//! docs/30 §30.9.4; the chapter is [rust/docs/07-metal-device.md](../../docs/07-metal-device.md).
//!
//! * [`device`]: the [`GpuDevice`] trait (the 22 `jm_*` functions of `jllm_metal.m`), `JMCmd`, errors.
//! * [`emu`]: `EmuDevice`, the CPU emulator loaded with `libloading`.
//! * `macos` (macOS only, **unverified**): `MetalDevice`, the Objective-C shim compiled by `build.rs`.
//! * [`metal`]: `Metal` (port of `Metal.java`): buffers, pipeline cache, page-offset wrap, dispatch / run / commit.
//! * [`params`], [`constants`], [`shader`], [`memory`]: `KernelParams` + `Params`, `MetalConstants`, the embedded
//!   `.metal` sources, `MetalMemory`.
//! * [`program`]: `DecodeProgram` (recorded decode step with `VAR_POS` / `VAR_SLOT` patches).
//! * [`kernels`]: `MetalKernels` (the writer per kernel, decode replay, concurrent groups).
//! * [`tuner`]: `MetalTuner` as a stub.

pub mod constants;
pub mod device;
pub mod emu;
pub mod kernels;
#[cfg(target_os = "macos")]
pub mod macos;
pub mod memory;
pub mod metal;
pub mod params;
pub mod program;
pub mod shader;
pub mod tuner;

pub use device::{BufHandle, GpuDevice, JMCmd, MetalError, Result};
pub use emu::{EmuDevice, emu_lock, find_emulator_library};
pub use kernels::{KernelConfig, KvDtype, MetalKernels};
#[cfg(target_os = "macos")]
pub use macos::MetalDevice;
pub use metal::{Buffer, Metal, OpenOptions};
pub use program::{DecodeProgram, Var};
