//! Port of `diffusion/Devices.java`: where the text encoders / UNet and the VAE run. Only the CPU float32 device
//! exists in this work package; `open("metal", …)` is a clear `Unsupported` until D7 (`MetalOps`) is ported.
//!
//! Rust owns the device through an `Arc<dyn Ops>` and the networks hold that handle (instead of Java's
//! `AutoCloseable` owner), so a pipeline owns its devices and drops them with its fields.

#![forbid(unsafe_code)]

use std::sync::Arc;

use jllm_base::{Error, Result};

use super::cpu_ops::CpuOps;
use super::ops::Ops;

/// The compute devices of a pipeline (Java `Devices`).
#[derive(Clone)]
pub struct Devices {
    main: Arc<dyn Ops>,
    vae: Arc<dyn Ops>,
    description: String,
}

impl Devices {
    pub fn new(main: Arc<dyn Ops>, vae: Arc<dyn Ops>, description: impl Into<String>) -> Devices {
        Devices { main, vae, description: description.into() }
    }

    pub fn main(&self) -> &dyn Ops {
        &*self.main
    }

    pub fn main_arc(&self) -> Arc<dyn Ops> {
        self.main.clone()
    }

    pub fn vae(&self) -> &dyn Ops {
        &*self.vae
    }

    pub fn vae_arc(&self) -> Arc<dyn Ops> {
        self.vae.clone()
    }

    pub fn description(&self) -> &str {
        &self.description
    }

    /// Bytes held on the device (Java: GPU buffers or the CPU's off-heap packed weights; 0 for the Rust CPU path).
    pub fn memory_bytes(&self) -> u64 {
        0
    }

    /// CPU in float32.
    pub fn cpu() -> Devices {
        Devices::cpu_with_threads(
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        )
    }

    /// CPU in float32 with a given thread-pool size.
    pub fn cpu_with_threads(threads: usize) -> Devices {
        let ops: Arc<dyn Ops> = Arc::new(CpuOps::with_threads(threads));
        Devices::new(ops.clone(), ops, "cpu float32")
    }

    /// `backend`: `auto`, `metal` or `cpu`; `precision`: `auto`, `f16` or `f32`; `xl`: an SDXL-type model (its VAE
    /// runs in float32 on the GPU). The Rust build has no Metal device yet (work package D7), so `auto` and `cpu`
    /// give the CPU device and `metal` is an `Unsupported` error.
    pub fn open(backend: &str, _precision: &str, _xl: bool) -> Result<Devices> {
        let b = backend.to_lowercase();
        if b == "metal" {
            return Err(Error::Unsupported(
                "the Metal backend is not ported yet (work package D7)".to_string(),
            ));
        }
        Ok(Devices::cpu())
    }
}
